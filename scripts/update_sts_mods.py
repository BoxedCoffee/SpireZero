from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any


JsonDict = dict[str, Any]


@dataclass(frozen=True, slots=True)
class ModSpec:
    name: str
    repo: str
    install_path: Path


def _github_json(url: str, *, token: str | None) -> JsonDict:
    req = urllib.request.Request(url)
    req.add_header("Accept", "application/vnd.github+json")
    req.add_header("X-GitHub-Api-Version", "2022-11-28")
    if token:
        req.add_header("Authorization", f"Bearer {token}")

    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download(url: str, dest: Path, *, token: str | None) -> None:
    req = urllib.request.Request(url)
    if token:
        req.add_header("Authorization", f"Bearer {token}")

    dest.parent.mkdir(parents=True, exist_ok=True)

    with urllib.request.urlopen(req, timeout=60) as resp:
        with dest.open("wb") as f:
            shutil.copyfileobj(resp, f)


def _pick_jar_asset(assets: list[JsonDict], mod_name: str) -> JsonDict | None:
    jar_assets = [a for a in assets if isinstance(a, dict) and str(a.get("name", "")).lower().endswith(".jar")]
    if not jar_assets:
        return None

    mod_name_l = mod_name.lower().replace(" ", "")
    for a in jar_assets:
        n = str(a.get("name", "")).lower().replace(" ", "")
        if mod_name_l in n:
            return a

    return jar_assets[0]


def update_mod(spec: ModSpec, *, token: str | None) -> tuple[bool, str]:
    release = _github_json(f"https://api.github.com/repos/{spec.repo}/releases/latest", token=token)
    assets = release.get("assets")
    if not isinstance(assets, list):
        return False, "no_assets"

    jar_asset = _pick_jar_asset(assets, spec.name)
    if jar_asset is None:
        return False, "no_jar_asset"

    url = str(jar_asset.get("browser_download_url", ""))
    if not url:
        return False, "missing_download_url"

    tag = str(release.get("tag_name", ""))

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "download.jar"
        _download(url, tmp, token=token)

        spec.install_path.parent.mkdir(parents=True, exist_ok=True)
        if spec.install_path.exists():
            backup = spec.install_path.with_suffix(spec.install_path.suffix + ".bak")
            try:
                shutil.copy2(spec.install_path, backup)
            except OSError:
                pass

        shutil.copy2(tmp, spec.install_path)

    return True, tag


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    default_game_dir = repo_root / "GOG" / "SlayTheSpire"
    game_dir = Path(os.environ.get("STS_GAME_DIR", str(default_game_dir)))
    mods_dir = Path(os.environ.get("STS_MODS_DIR", str(game_dir / "mods")))

    token = os.environ.get("GITHUB_TOKEN")

    specs_all = [
        ModSpec(name="ModTheSpire", repo="kiooeht/ModTheSpire", install_path=game_dir / "ModTheSpire.jar"),
        ModSpec(name="BaseMod", repo="daviscook477/BaseMod", install_path=mods_dir / "BaseMod.jar"),
        ModSpec(name="SuperFastMode", repo="Skrelpoid/SuperFastMode", install_path=mods_dir / "SuperFastMode.jar"),
    ]

    only_raw = os.environ.get("STS_UPDATE_ONLY")
    if only_raw:
        only = {x.strip().lower() for x in only_raw.split(",") if x.strip()}
        specs = [s for s in specs_all if s.name.lower() in only]
    else:
        specs = specs_all

    ok = True
    for spec in specs:
        try:
            changed, tag = update_mod(spec, token=token)
            if changed:
                sys.stdout.write(f"{spec.name}: updated ({tag}) -> {spec.install_path}\n")
            else:
                sys.stdout.write(f"{spec.name}: not updated ({tag})\n")
        except Exception as e:
            ok = False
            sys.stderr.write(f"{spec.name}: FAILED ({spec.repo}) {e}\n")

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
