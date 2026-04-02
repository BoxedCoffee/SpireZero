import json
from pathlib import Path


def main() -> int:
    log_path = Path("checkpoints/run_09_act1/metrics.jsonl")
    clean_path = Path("checkpoints/run_09_act1/metrics_clean.jsonl")

    data: dict[int, dict] = {}
    with log_path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            row = json.loads(s)
            ep = row.get("episode")
            if isinstance(ep, int):
                data[int(ep)] = row

    with clean_path.open("w", encoding="utf-8") as f:
        for ep in sorted(data.keys()):
            f.write(json.dumps(data[ep], ensure_ascii=False) + "\n")

    print(f"Cleaned {len(data)} unique episodes -> {clean_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
