"""Package entry point enabling `python -m carat_pq` execution."""

from __future__ import annotations

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
