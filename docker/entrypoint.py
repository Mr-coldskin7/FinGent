"""Check that the sandbox is one, then run the command. Any gap stops the run.

Trusting the `docker run` flags is not enough: a changed flag would go unnoticed.
"""

from __future__ import annotations

import os
import re
import socket
import sys
from pathlib import Path

APP = Path("/app")
SECRET = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|WEBHOOK|CREDENTIAL", re.I)
# The live layer needs exactly one secret: the key of the model under test.
ALLOWED_SECRETS = {"offline": set(), "live": {"QIANWEN_API_KEY"}}
PUBLIC = {"GPG_KEY"}  # set by the Python base image: the fingerprint of its release key


def _writable(path: Path) -> bool:
    probe = path / ".sandbox-probe"
    try:
        probe.touch()
    except OSError:
        return False
    probe.unlink()
    return True


def _online() -> bool:
    for host in ("1.1.1.1", "8.8.8.8"):
        try:
            socket.create_connection((host, 443), timeout=1).close()
            return True
        except OSError:
            continue
    return False


def problems(mode: str) -> list[str]:
    if mode not in ALLOWED_SECRETS:
        return [f"unknown FINGENT_SANDBOX mode {mode!r}"]
    status = Path("/proc/self/status").read_text()
    found = []
    if os.getuid() == 0:
        found.append("running as root")
    if not re.search(r"^CapEff:\s*0+$", status, re.M):
        found.append("has Linux capabilities")
    if not re.search(r"^NoNewPrivs:\s*1$", status, re.M):
        found.append("new privileges are allowed")
    found += [f"{p} is writable" for p in (APP, Path("/opt/venv")) if _writable(p)]
    found += [f"{p} is in the image" for p in APP.rglob(".env")]
    if (APP / ".git").exists():
        found.append(".git is in the image")
    extra = {n for n in os.environ if SECRET.search(n)} - ALLOWED_SECRETS[mode] - PUBLIC
    if extra:
        found.append(f"unexpected secrets in the environment: {sorted(extra)}")
    if mode == "offline" and _online():
        found.append("the network is reachable")
    return found


def main() -> None:
    mode = os.environ.get("FINGENT_SANDBOX", "")
    found = problems(mode)
    if found:
        sys.exit("sandbox check failed: " + "; ".join(found))
    print(f"sandbox: {mode}, isolation checks passed", file=sys.stderr, flush=True)
    os.execvp(sys.argv[1], sys.argv[1:])


if __name__ == "__main__":
    main()
