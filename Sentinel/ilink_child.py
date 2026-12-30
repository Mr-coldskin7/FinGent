"""Private subprocess adapter. Credentials travel over pipes, never in process arguments."""

from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path
from typing import BinaryIO


def lock_driver(directory: Path) -> BinaryIO:
    """Use the same lock file as the upstream daemon/bind. Closing releases the lock."""
    handle = (directory / "ilink-driver.lock").open("a+b")
    try:
        if sys.platform == "win32":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return handle
    except OSError:
        handle.close()
        raise


def main() -> int:
    script = Path(sys.argv[1])
    args = json.loads(sys.stdin.readline())
    sys.argv = [str(script), *args]
    sys.path[0] = str(script.parent)
    # Use the upstream Python entry points only where the normal CLI cannot
    # return a full QR id over a pipe or cannot lock the driver on Windows.
    qr = args[0] == "qrcode"
    win_bind = args[0] == "bind" and sys.platform == "win32"
    if qr or win_bind:
        source = script.read_bytes()
        if qr and b"def _fetch_qrcode(" in source and b"def _print_qrcode(" in source:
            bridge = runpy.run_path(str(script))
            qr_id = bridge["_print_qrcode"](bridge["_fetch_qrcode"]())
            print(f"QR_CODE:{qr_id}")
            return 0
        if win_bind and b"def _acquire_bind_driver_lock(" in source:
            bridge = runpy.run_path(str(script))
            bind = bridge["cmd_bind"]
            bind.__globals__["_acquire_bind_driver_lock"] = lambda directory: (
                lock_driver(Path(directory))
            )
            return bind()
    runpy.run_path(str(script), run_name="__main__")
    return 0


if __name__ == "__main__":
    sys.exit(main())
