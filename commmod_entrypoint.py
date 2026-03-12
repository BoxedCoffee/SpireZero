from __future__ import annotations

import asyncio
import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root))

    from spirezero.commmod_controller import _main

    asyncio.run(_main())


if __name__ == "__main__":
    main()
