"""Wrapper for the table builder: same arguments as `python -m soundloc.table_builder`.

    .venv/bin/python spikes/room_recheck/build_table.py spikes/room_recheck/configs/r0__white50__points.toml \
        --out .cache/room_recheck --jobs 3
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from soundloc.table_builder import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
