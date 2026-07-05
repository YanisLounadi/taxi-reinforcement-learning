"""Programmatic diagrams for the report (none needed yet).

The matplotlib figures of the benchmark/sweep runs cover the report's
illustration needs; this module keeps the build hook so a Pillow diagram
(architecture, timeline) can be added later without touching build.py.

Run:  python -m engine.assets.diagrams
"""

from __future__ import annotations

from pathlib import Path


def render_all(force: bool = False) -> list[Path]:
    """Render every programmatic diagram. Currently none."""
    return []


if __name__ == "__main__":
    out = render_all(force=True)
    print(f"[diagram] {len(out)} rendered")
