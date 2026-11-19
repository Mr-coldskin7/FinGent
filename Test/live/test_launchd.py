import plistlib
from pathlib import Path

from Live.launchd import LABEL, plist_xml


def test_plist_has_schedule_and_paths():
    d = plistlib.loads(plist_xml(Path("/p"), "/usr/local/bin/uv").encode())
    assert d["Label"] == LABEL == "com.fingent.live.daily"
    assert d["StartCalendarInterval"] == {"Hour": 6, "Minute": 30}
    assert d["ProgramArguments"][:4] == [
        "/usr/local/bin/uv",
        "run",
        "--directory",
        "/p",
    ]
    assert d["ProgramArguments"][-2:] == ["-m", "Live.daily"]
    assert d["StandardOutPath"].startswith("/p/logs/") and d[
        "StandardErrorPath"
    ].startswith("/p/logs/")
    assert d["RunAtLoad"] is False and d["WorkingDirectory"] == "/p"
