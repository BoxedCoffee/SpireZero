from __future__ import annotations

import asyncio
import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root))

    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    from spirezero.commmod_controller import _main_with_steps

    asyncio.run(_main_with_steps(steps))


if __name__ == "__main__":
    main()
