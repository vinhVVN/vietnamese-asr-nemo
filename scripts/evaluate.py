"""Invoke the evaluate command from a Python script."""
import sys

from vietnamese_asr.cli import main

if __name__ == "__main__":
    sys.argv.insert(1, "evaluate")
    raise SystemExit(main())
