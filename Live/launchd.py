"""生成 / 安装 macOS launchd 定时任务：每天本机时间 06:30 运行 `python -m Live.daily`。

uv run python -m Live.launchd print       # 只打印 plist
uv run python -m Live.launchd install     # 写入 ~/Library/LaunchAgents 并加载（会改动用户系统）
uv run python -m Live.launchd uninstall
"""

from __future__ import annotations

import argparse
import os
import plistlib
import shutil
import subprocess
from pathlib import Path

from Live.config import PROJECT_ROOT

LABEL = "com.fingent.live.daily"
PLIST_PATH = Path.home() / "Library/LaunchAgents" / f"{LABEL}.plist"


def plist_xml(project_dir: Path, uv_path: str, hour: int = 6, minute: int = 30) -> str:
    log = str(Path(project_dir) / "logs" / "live.log")
    data = {
        "Label": LABEL,
        "ProgramArguments": [
            uv_path,
            "run",
            "--directory",
            str(project_dir),
            "python",
            "-m",
            "Live.daily",
        ],
        "WorkingDirectory": str(project_dir),
        "StartCalendarInterval": {"Hour": hour, "Minute": minute},  # 本机时区
        "StandardOutPath": log,
        "StandardErrorPath": log,
        "RunAtLoad": False,
    }
    return plistlib.dumps(data).decode("utf-8")


def _domain() -> str:
    return f"gui/{os.getuid()}"


def install(project_dir: Path = PROJECT_ROOT) -> Path:
    uv = shutil.which("uv")
    if not uv:
        raise SystemExit("找不到 uv，请先安装或把它加入 PATH")
    (project_dir / "logs").mkdir(exist_ok=True)
    PLIST_PATH.parent.mkdir(parents=True, exist_ok=True)
    if PLIST_PATH.exists():
        subprocess.run(
            ["launchctl", "bootout", _domain(), str(PLIST_PATH)], check=False
        )
    PLIST_PATH.write_text(plist_xml(project_dir, uv), encoding="utf-8")
    subprocess.run(["launchctl", "bootstrap", _domain(), str(PLIST_PATH)], check=True)
    return PLIST_PATH


def uninstall() -> None:
    if PLIST_PATH.exists():
        subprocess.run(
            ["launchctl", "bootout", _domain(), str(PLIST_PATH)], check=False
        )
        PLIST_PATH.unlink()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="FinGent 实时运行 launchd 定时任务")
    ap.add_argument("action", choices=["print", "install", "uninstall"])
    args = ap.parse_args(argv)
    if args.action == "print":
        print(plist_xml(PROJECT_ROOT, shutil.which("uv") or "uv"))
    elif args.action == "install":
        print(f"已安装：{install()}")
    else:
        uninstall()
        print("已卸载")


if __name__ == "__main__":
    main()
