"""Render command outputs as styled "terminal window" PNGs.

Input : figures/src/<name>.txt   (a captured command + its output)
Output: figures/<name>.png

Convention inside a source file:
  - a line starting with "$ "  is a shell prompt (rendered in accent green)
  - a line starting with "#"    is a comment / annotation (rendered dim)
  - everything else is plain output.

Pure Pillow (no headless browser). Cached by mtime: a PNG is only
regenerated when its source is newer, so repeated builds are cheap.
"""

from __future__ import annotations

from pathlib import Path

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:  # pragma: no cover - pillow is a hard dep, guarded for safety
    Image = None  # type: ignore

from engine import config

# ---------- Look & feel ----------

SCALE = 2  # supersampling for crisp text once embedded at 16 cm
FONT_PX = 15 * SCALE
LINE_H = 21 * SCALE
PAD = 22 * SCALE
TITLEBAR_H = 34 * SCALE
RADIUS = 12 * SCALE
MAX_COLS = 100  # wrap guard; sources are trimmed to fit

BG = (30, 30, 46)  # window body
TITLEBAR = (45, 45, 58)
FG = (222, 222, 228)  # plain output
PROMPT = (108, 240, 154)  # "$ " lines
COMMENT = (128, 132, 150)  # "#" lines
DOTS = [(255, 95, 86), (255, 189, 46), (39, 201, 63)]

# macOS monospace faces, first that exists wins.
_FONT_CANDIDATES = [
    ("/System/Library/Fonts/Menlo.ttc", 0),
    ("/System/Library/Fonts/SFNSMono.ttf", 0),
    ("/Library/Fonts/Menlo.ttc", 0),
    ("/System/Library/Fonts/Monaco.ttf", 0),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 0),
]


def _load_font() -> "ImageFont.FreeTypeFont":
    for path, idx in _FONT_CANDIDATES:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, FONT_PX, index=idx)
            except OSError:
                continue
    return ImageFont.load_default()


def _colour_for(line: str) -> tuple[int, int, int]:
    if line.startswith("$ ") or line == "$":
        return PROMPT
    if line.lstrip().startswith("#"):
        return COMMENT
    return FG


def _render(src: Path, dst: Path) -> None:
    font = _load_font()
    raw = src.read_text(encoding="utf-8").rstrip("\n").split("\n")
    lines = [ln.rstrip() for ln in raw]

    # Measure with a reference glyph (monospace → constant advance).
    char_w = font.getlength("M")
    width_cols = min(MAX_COLS, max((len(ln) for ln in lines), default=1))
    width = int(PAD * 2 + char_w * max(width_cols, 8))
    height = int(TITLEBAR_H + PAD * 2 + LINE_H * max(len(lines), 1))

    img = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(img)

    # Rounded window body + title bar.
    draw.rounded_rectangle([0, 0, width - 1, height - 1], radius=RADIUS, fill=BG)
    draw.rounded_rectangle(
        [0, 0, width - 1, TITLEBAR_H + RADIUS], radius=RADIUS, fill=TITLEBAR
    )
    draw.rectangle([0, TITLEBAR_H, width - 1, TITLEBAR_H + 1], fill=BG)
    for i, colour in enumerate(DOTS):
        cx = PAD + i * (14 * SCALE)
        cy = TITLEBAR_H // 2
        r = 6 * SCALE
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=colour)

    y = TITLEBAR_H + PAD
    for line in lines:
        draw.text((PAD, y), line[:MAX_COLS], font=font, fill=_colour_for(line))
        y += LINE_H

    dst.parent.mkdir(parents=True, exist_ok=True)
    img.save(dst)


def render_all(force: bool = False) -> list[Path]:
    """Render every figures/src/*.txt whose PNG is missing or stale.

    Returns the list of PNGs that were (re)generated.
    """
    if Image is None:  # pragma: no cover
        print("[figures] Pillow unavailable — skipping terminal renders")
        return []

    src_dir = config.FIGURES_DIR / "src"
    if not src_dir.is_dir():
        return []

    generated: list[Path] = []
    for src in sorted(src_dir.glob("*.txt")):
        dst = config.FIGURES_DIR / f"{src.stem}.png"
        if not force and dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
            continue
        _render(src, dst)
        generated.append(dst)
    return generated


if __name__ == "__main__":
    import sys

    out = render_all(force="--force" in sys.argv)
    if out:
        for p in out:
            print(f"[figures] {p.name}")
    else:
        print("[figures] up to date")
