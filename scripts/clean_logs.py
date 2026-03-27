from __future__ import annotations

import argparse
import time
import zipfile
from pathlib import Path


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--logs-dir", type=str, default="logs")
    p.add_argument("--days", type=int, default=7)
    p.add_argument("--zip", action="store_true")
    p.add_argument("--output", type=str, default="")
    p.add_argument("--purge-smoke", action="store_true")
    return p.parse_args()


def _iter_targets(logs_dir: Path):
    for rel in ("mismatch_reports", "parity"):
        d = logs_dir / rel
        if d.exists():
            yield d


def _iter_smoke_files(logs_dir: Path):
    base = logs_dir / "smoke_test.jsonl"
    if base.exists():
        yield base
    for p in logs_dir.glob("smoke_test.jsonl.*"):
        if p.is_file():
            yield p


def main() -> int:
    args = _parse_args()
    logs_dir = Path(args.logs_dir)
    if not logs_dir.is_absolute():
        logs_dir = (Path(__file__).resolve().parents[1] / logs_dir).resolve()

    days = int(args.days)
    cutoff = time.time() - (days * 86400)

    files: list[Path] = []
    for d in _iter_targets(logs_dir):
        for p in d.rglob("*"):
            if not p.is_file():
                continue
            try:
                if p.stat().st_mtime <= cutoff:
                    files.append(p)
            except OSError:
                continue

    if args.purge_smoke:
        files.extend(list(_iter_smoke_files(logs_dir)))

    if not files:
        print("no matching log files")
        return 0

    if args.zip:
        out = str(args.output).strip()
        if out:
            out_path = Path(out)
            if not out_path.is_absolute():
                out_path = (logs_dir / out_path).resolve()
        else:
            ts = time.strftime("%Y%m%d_%H%M%S")
            out_path = logs_dir / f"archive_{ts}.zip"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in files:
                arcname = p.relative_to(logs_dir)
                zf.write(p, arcname.as_posix())
        print(f"wrote_zip={out_path}")

    deleted = 0
    for p in files:
        try:
            p.unlink()
            deleted += 1
        except OSError:
            continue

    print(f"deleted={deleted}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
