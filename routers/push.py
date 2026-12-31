"""Authenticated push settings. Return only allowlisted status and delivery fields."""

from __future__ import annotations

import asyncio
import base64
import os
import re
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from urllib.parse import urlsplit

from fastapi import APIRouter, FastAPI, HTTPException, Response
from pydantic import BaseModel, StrictBool

from Sentinel.email_push import mailbox
from Sentinel.ilink_bridge import (
    CONTEXT_TTL,
    ERRORS,
    REFRESH,
    driver_dir,
    has_ilink_files,
    ilink_paths,
    inspect_ilink_state,
    run_bridge,
)
from Sentinel.ilink_child import lock_driver
from Sentinel.ilink_ops import demo_alert, poll_once
from Sentinel.notifier import notify_alert
from Sentinel.store import SentinelStore

BRIDGE_REQUIRED = "请先在上方填写有效的微信 iLink 桥接脚本路径（ilink.py）并保存"
LOCKED = "检测到后台轮询正在占用会话锁，请先停止后台 watch 再绑定"
QR_FAILED = "无法获取微信二维码，请检查桥接脚本和网络后重试"
QR_TYPES = {"png": "png", "jpg": "jpeg", "jpeg": "jpeg", "webp": "webp", "gif": "gif"}
SESSION_FILES = (
    "session.json",
    "owner.json",
    "contacts.json",
    "bind_state.json",
    "seen_ids.json",
    "token_stale.json",
    "unknown_senders.json",
    "quote_cache.json",
    "delivery_pending.json",
    "send_ledger.json",
    "send_audit.jsonl",
    *(f"qrcode.{ext}" for ext in QR_TYPES),
)


class BridgeJobs:
    """Serialize mutations for the local app's single shared bridge session."""

    def __init__(self) -> None:
        self.lock = asyncio.Lock()
        self.task: asyncio.Task[None] | None = None
        self.active = ""
        self.event = ""

    async def stop(self) -> None:
        if self.task:
            self.task.cancel()
            with suppress(asyncio.CancelledError):
                await self.task
            self.task = None
        self.active = ""
        self.event = ""

    def start(self, script: Path, data: Path, command: str, *args: str) -> None:
        self.event = ""
        self.active = command

        async def watch() -> None:
            try:
                login = command == "login"
                code, output = await run_bridge(
                    script, data, command, *args, timeout_s=300 if login else 650
                )
                state = inspect_ilink_state(data)
                if login:
                    self.event = (
                        "logged_in" if not code and state.logged_in else "login_failed"
                    )
                elif code == 5 or b"BIND_DRIVER_RUNNING" in output:
                    self.event = "driver_locked"
                else:
                    self.event = "bound" if state.owner_ids else "bind_failed"
            finally:
                self.active = ""

        self.task = asyncio.create_task(watch())


jobs = BridgeJobs()


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        yield
    finally:
        await jobs.stop()


router = APIRouter(prefix="/api/v1/push", tags=["push-settings"], lifespan=lifespan)


def _bridge() -> tuple[Path, Path]:
    script, data = ilink_paths()
    if not script or not script.is_file():
        raise HTTPException(400, BRIDGE_REQUIRED)
    return script, data


def _webhook(key: str) -> bool:
    return bool(os.environ.get(key, "").strip())


@router.get("/status")
async def current_status() -> dict[str, Any]:
    script, data = ilink_paths()
    ready = bool(script and script.is_file())
    state = inspect_ilink_state(data)
    ages = [state.ages.get(uid) for uid in state.owner_ids]
    fresh = (
        state.logged_in
        and bool(ages)
        and all(age is not None and age < CONTEXT_TTL for age in ages)
    )
    return {
        "success": True,
        "channels": {
            "feishu": _webhook("FEISHU_WEBHOOK_URL"),
            "wecom": _webhook("WECOM_WEBHOOK_URL"),
            "email": mailbox() is not None,
            "ilink": ready and fresh,
        },
        "ilink": {
            "bridge_configured": bool(script),
            "bridge_ready": ready,
            "logged_in": state.logged_in,
            "owner_count": len(ages),
            "session_ages_sec": [int(age) if age is not None else None for age in ages],
            "context_ttl_sec": CONTEXT_TTL,
            "context_fresh": fresh,
            "login_in_progress": jobs.active == "login",
            "bind_in_progress": jobs.active == "bind",
            "last_event": jobs.event,
        },
    }


def _qr_images(data: Path) -> dict[Path, int]:
    images = {}
    for ext in QR_TYPES:
        path = data / f"qrcode.{ext}"
        if path.is_symlink():
            raise OSError
        if path.is_file():
            stat = path.stat()
            if stat.st_nlink != 1:
                raise OSError
            images[path] = stat.st_mtime_ns
    return images


def _qr_content(data: Path, before: dict[Path, int], output: str) -> str:
    # Do not follow a path supplied in stdout or return an earlier login image.
    for path, stamp in _qr_images(data).items():
        if before.get(path) != stamp and 0 < path.stat().st_size <= 2_000_000:
            mime = QR_TYPES[path.suffix[1:]]
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            return f"data:image/{mime};base64,{encoded}"
    link = re.search(r"^QR_URL:(https://[^\s]+)", output, re.M)
    if link:
        parts = urlsplit(link[1])
        if parts.hostname and not parts.username and not parts.password:
            return link[1]
    raise HTTPException(502, QR_FAILED)


def _check_directory(data: Path) -> None:
    # A user-selected folder may belong to another app. Never claim its
    # session.json or QR files just because their names happen to match.
    if (data / ".fingent-ilink").is_file() or has_ilink_files(data):
        return
    if any((data / name).exists() for name in SESSION_FILES):
        raise HTTPException(409, "无法确认这是微信 iLink 会话目录，请检查上方路径")


@router.post("/ilink/qrcode")
async def qrcode(response: Response):
    response.headers["Cache-Control"] = "no-store"
    async with jobs.lock:
        script, data = _bridge()
        if jobs.active == "bind":
            raise HTTPException(409, "请先完成或清除微信绑定")
        await jobs.stop()
        try:
            data.mkdir(mode=0o700, parents=True, exist_ok=True)
            _check_directory(data)
            (data / ".fingent-ilink").touch(exist_ok=True)
            before = _qr_images(data)
            code, raw = await run_bridge(script, data, "qrcode", timeout_s=20)
            output = raw.decode("utf-8", "replace")
            ids = re.findall(r"^QR_CODE:([^\s]+)\r?$", output, re.M)
            if code or not ids or ids[-1].endswith("..."):
                raise HTTPException(502, QR_FAILED)
            image = _qr_content(data, before, output)
        except (OSError, ValueError):
            raise HTTPException(502, QR_FAILED) from None
        jobs.start(script, data, "login", ids[-1])
        return {
            "success": True,
            "qr_data_url": image,
            "message": "请使用手机微信扫描二维码确认登录",
        }


@router.post("/ilink/bind")
async def bind():
    async with jobs.lock:
        script, data = _bridge()
        state = inspect_ilink_state(data)
        if not state.logged_in or jobs.active == "login":
            raise HTTPException(400, "请先扫码登录微信")
        if jobs.active == "bind":
            return {
                "success": True,
                "message": "微信绑定进行中，请向机器人发送一条消息",
            }
        if state.owner_ids:
            return {"success": True, "message": "微信已绑定"}
        try:
            with lock_driver(driver_dir(data)):
                pass  # The child reacquires this lock for the entire binding window.
        except OSError:
            raise HTTPException(409, LOCKED) from None
        jobs.start(script, data, "bind")
        return {
            "success": True,
            "message": "已开启 10 分钟绑定窗口，请在手机微信向机器人发送任意一条消息（如“你好”）完成绑定",
        }


@router.post("/ilink/poll")
async def poll():
    async with jobs.lock:
        script, data = _bridge()
        if jobs.active:
            raise HTTPException(409, "请等待微信登录或绑定完成")
        ok = await poll_once(script, data, report=lambda _: None) == 0
        status = await current_status()
        message = "同步失败，请检查登录、绑定和后台轮询状态"
        if ok:
            message = (
                "消息已同步"
                if status["ilink"]["context_fresh"]
                else "未收到新会话，请向机器人发送消息后再同步"
            )
        return {"success": ok, "status": status, "message": message}


@router.post("/ilink/logout")
async def logout():
    async with jobs.lock:
        await jobs.stop()
        _, data = ilink_paths()
        if data.is_dir():
            _check_directory(data)
            try:
                with lock_driver(driver_dir(data)):
                    for name in SESSION_FILES:
                        (data / name).unlink(missing_ok=True)
                    (data / ".fingent-ilink").unlink(missing_ok=True)
            except OSError:
                raise HTTPException(
                    409, "清除未完成，请停止后台轮询并检查会话目录权限"
                ) from None
        return {"success": True, "message": "已清除本机微信 iLink 登录态与绑定信息"}


class PushTest(BaseModel):
    dry_run: StrictBool = False


@router.post("/test")
async def send_test(req: PushTest):
    async with jobs.lock:
        with TemporaryDirectory() as tmp:
            logs = await notify_alert(
                demo_alert(),
                SentinelStore(Path(tmp) / "test.db"),
                dry_run=req.dry_run,
                preview_all=True,
            )
        # The shared schema calls both WeCom and iLink "wecom". Preserve its
        # push IDs while distinguishing their receipts in the settings UI.
        wecom = _webhook("WECOM_WEBHOOK_URL")
        results = []
        for log in logs:
            channel = log.channel
            if channel == "wecom" and (not wecom or log.push_id.endswith("_ilink")):
                channel = "ilink"
            error = log.error
            if error:
                if channel == "email":
                    pass  # written for people, without secrets
                elif channel != "ilink":
                    error = "发送失败，请检查机器人地址、签名和网络"
                elif error == REFRESH:
                    error = "未收到新会话，请向机器人发送消息后再同步"
                elif error not in ERRORS.values() and error not in {
                    "iLink 未绑定 Owner",
                    "iLink 桥接脚本不存在",
                    "iLink 调用超时",
                    "iLink 桥接启动失败",
                    "iLink 桥接调用失败",
                }:
                    error = "微信发送失败，请检查会话状态"
            results.append(
                {
                    "channel": channel,
                    "push_id": log.push_id,
                    "status": log.status,
                    "sent_at": log.sent_at,
                    "error": error,
                }
            )
        return {"success": True, "results": results}
