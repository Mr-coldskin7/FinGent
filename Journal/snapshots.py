"""内容寻址快照：规范化 JSON 的 SHA-256 作 id，gzip 存储，已存在不重写。"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path


def _canonical(obj: dict) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode(
        "utf-8"
    )


def _path(sha: str, root: Path) -> Path:
    return Path(root) / sha[:2] / f"{sha}.json.gz"


def write_snapshot(obj: dict, root: Path) -> str:
    blob = _canonical(obj)
    sha = hashlib.sha256(blob).hexdigest()
    path = _path(sha, root)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".tmp{os.getpid()}")
        tmp.write_bytes(gzip.compress(blob, mtime=0))
        os.replace(tmp, path)
    return sha


def read_snapshot(sha: str, root: Path) -> dict:
    return json.loads(gzip.decompress(_path(sha, root).read_bytes()).decode("utf-8"))
