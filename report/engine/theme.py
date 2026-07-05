"""Visual theme — colors and small XML helpers shared across the engine."""

from __future__ import annotations

from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import RGBColor

# Primary accent — Epitech blue.
ACCENT_HEX = "0032A0"
ACCENT_RGB = RGBColor(0x00, 0x32, 0xA0)

GRAY_RULE_HEX = "BFBFBF"
GRAY_CAPTION_HEX = "555555"
GRAY_SUBTLE_HEX = "888888"

CODE_BG_HEX = "F3F3F3"
CODE_BORDER_HEX = "D0D0D0"


# ---------- XML helpers ----------


def make_bottom_border(
    *,
    color_hex: str = ACCENT_HEX,
    size: int = 12,
    space: int = 4,
) -> OxmlElement:
    """Return a w:pBdr element with a single bottom border.

    `size` is in eighths of a point (so 12 = 1.5 pt, 8 = 1 pt).
    """
    pbdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), str(size))
    bottom.set(qn("w:space"), str(space))
    bottom.set(qn("w:color"), color_hex)
    pbdr.append(bottom)
    return pbdr


def make_left_border(
    *,
    color_hex: str = ACCENT_HEX,
    size: int = 24,
    space: int = 8,
) -> OxmlElement:
    """Return a w:pBdr with a single left border — pull-quote style bar."""
    pbdr = OxmlElement("w:pBdr")
    left = OxmlElement("w:left")
    left.set(qn("w:val"), "single")
    left.set(qn("w:sz"), str(size))
    left.set(qn("w:space"), str(space))
    left.set(qn("w:color"), color_hex)
    pbdr.append(left)
    return pbdr


def make_box_border(
    *,
    color_hex: str = CODE_BORDER_HEX,
    size: int = 4,
    space: int = 4,
) -> OxmlElement:
    """Return a w:pBdr with all four thin borders (code blocks, boxes)."""
    pbdr = OxmlElement("w:pBdr")
    for side in ("top", "left", "bottom", "right"):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), str(size))
        el.set(qn("w:space"), str(space))
        el.set(qn("w:color"), color_hex)
        pbdr.append(el)
    return pbdr


def set_shading(pPr: OxmlElement, fill_hex: str) -> None:
    """Add a w:shd (shading = background fill) element to a pPr."""
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill_hex)
    pPr.append(shd)


def apply_pPr_element(paragraph, element: OxmlElement) -> None:
    """Append an XML element (border, shading, etc.) to a paragraph's pPr."""
    pPr = paragraph._p.get_or_add_pPr()
    pPr.append(element)
