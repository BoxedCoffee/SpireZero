from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import NamedTuple


class CheckResult(NamedTuple):
    ok: bool
    message: str


def _exists(path: Path) -> CheckResult:
    if path.exists():
        return CheckResult(True, f"OK: {path}")
    return CheckResult(False, f"MISSING: {path}")


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _parse_commmod_command(config_text: str) -> str | None:
    for line in config_text.splitlines():
        if line.strip().lower().startswith("command="):
            return line.split("=", 1)[1].strip()
    return None


def _extract_windows_exe(cmd: str) -> str | None:
    cmd = cmd.strip()
    if not cmd:
        return None

    if cmd[0] == '"':
        end = cmd.find('"', 1)
        if end != -1:
            return cmd[1:end]

    cmd = _unescape_windows_path(cmd)

    m = re.match(r"^([^\s]+)\s+", cmd)
    if m:
        return m.group(1)

    return cmd


def _unescape_windows_path(p: str) -> str:
    # CommunicationMod config is a Java properties file, so it may escape ':' as '\:'
    # and backslashes as '\\'.
    return p.replace("\\:", ":").replace("\\\\", "\\")


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    default_game_dir = repo_root / "GOG" / "SlayTheSpire"
    game_dir = Path(os.environ.get("STS_GAME_DIR", str(default_game_dir)))
    mods_dir = Path(os.environ.get("STS_MODS_DIR", str(game_dir / "mods")))
    local_appdata = Path(os.environ.get("LOCALAPPDATA", ""))

    checks: list[CheckResult] = []

    checks.append(_exists(game_dir))
    checks.append(_exists(game_dir / "desktop-1.0.jar"))
    checks.append(_exists(game_dir / "ModTheSpire.jar"))
    checks.append(_exists(game_dir / "RunModded.bat"))

    checks.append(_exists(mods_dir))
    checks.append(_exists(mods_dir / "BaseMod.jar"))
    checks.append(_exists(mods_dir / "CommunicationMod.jar"))

    superfast = mods_dir / "SuperFastMode.jar"
    if superfast.exists():
        checks.append(CheckResult(True, f"OK: {superfast}"))
    else:
        checks.append(CheckResult(True, f"OPTIONAL MISSING: {superfast}"))

    config_path = local_appdata / "ModTheSpire" / "CommunicationMod" / "config.properties"
    if config_path.exists():
        checks.append(CheckResult(True, f"OK: {config_path}"))
        text = _read_text(config_path) or ""
        cmd = _parse_commmod_command(text)
        if cmd is None:
            checks.append(CheckResult(False, "MISSING: CommunicationMod config `command=`"))
        else:
            checks.append(CheckResult(True, f"OK: CommunicationMod command={cmd}"))
            exe = _extract_windows_exe(cmd)
            if exe is not None:
                exe_path = Path(_unescape_windows_path(exe))
                checks.append(CheckResult(exe_path.exists(), f"{'OK' if exe_path.exists() else 'MISSING'}: python exe {exe_path}"))
            if "commmod_entrypoint.py" in cmd.replace("\\", "/"):
                checks.append(CheckResult(True, "OK: commmod_entrypoint configured"))
            else:
                checks.append(CheckResult(False, "MISMATCH: command does not reference commmod_entrypoint.py"))
    else:
        checks.append(CheckResult(False, f"MISSING: {config_path}"))

    try:
        import numpy  # noqa: F401

        checks.append(CheckResult(True, "OK: numpy import"))
    except Exception as e:
        checks.append(CheckResult(False, f"MISSING: numpy import failed ({e})"))

    sys.path.insert(0, str(repo_root))

    try:
        import spirezero  # noqa: F401

        checks.append(CheckResult(True, "OK: spirezero import"))
    except Exception as e:
        checks.append(CheckResult(False, f"MISSING: spirezero import failed ({e})"))

    ok = all(c.ok for c in checks)

    for c in checks:
        sys.stdout.write(c.message + "\n")

    if not ok:
        sys.stdout.write("\nFix suggestions:\n")
        sys.stdout.write(f"- Set STS_GAME_DIR to your install (current: {game_dir})\n")
        sys.stdout.write("- Ensure CommunicationMod config points at: python -u <repo>\\commmod_entrypoint.py 1000\n")
        sys.stdout.write("- Install deps: python -m pip install -r requirements.txt\n")

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
