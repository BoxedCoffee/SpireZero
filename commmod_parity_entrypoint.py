from __future__ import annotations

import asyncio
import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root))

    sys.stdout.write("ready\n")
    sys.stdout.flush()

    from spirezero.parity_controller import _main

    asyncio.run(_main(sys.argv[1:]))


if __name__ == "__main__":
    main()
