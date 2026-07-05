"""Cover page — produced programmatically.

Layout (A4, centered): module kicker at the top, main title framed by
accent rules, subtitle, then authors + date block near the bottom with a
discreet group mention. No logos.

`different_first_page_header_footer = True` on the first Word section so
the cover AND the sommaire (which share section 0, whose header/footer
stay empty) show neither running header nor page number.
"""

from __future__ import annotations

from dataclasses import dataclass

from docx.document import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.shared import Pt, RGBColor

from engine import config, theme


@dataclass
class CoverSection:
    key: str = "cover"

    def render(self, document: Document) -> None:
        section = document.sections[0]
        # Keep header/footer off the cover; section 0's default
        # header/footer stay empty for the sommaire pages too.
        section.different_first_page_header_footer = True

        # Module kicker at the top.
        _centered(
            document,
            config.MODULE,
            size=12,
            bold=True,
            color=RGBColor(0x55, 0x55, 0x55),
        )

        _spacer(document, 6)

        # Main title framed by accent rules.
        rule_above = document.add_paragraph()
        rule_above.alignment = WD_ALIGN_PARAGRAPH.CENTER
        theme.apply_pPr_element(
            rule_above,
            theme.make_bottom_border(color_hex=theme.ACCENT_HEX, size=16, space=0),
        )

        _centered(document, config.TITLE, size=28, bold=True, color=theme.ACCENT_RGB)
        _centered(document, config.SUBTITLE, size=13, italic=True)

        rule_below = document.add_paragraph()
        rule_below.alignment = WD_ALIGN_PARAGRAPH.CENTER
        theme.apply_pPr_element(
            rule_below,
            theme.make_bottom_border(color_hex=theme.ACCENT_HEX, size=16, space=0),
        )

        _spacer(document, 10)

        # Authors + date block.
        _centered(document, config.AUTHORS, size=16, bold=True)
        _centered(
            document,
            config.PUBLICATION_DATE,
            size=11,
            italic=True,
            color=RGBColor(0x55, 0x55, 0x55),
        )

        _spacer(document, 2)

        # Discreet restricted-diffusion mention.
        _centered(
            document, config.COVER_MENTION, size=9, color=RGBColor(0x88, 0x88, 0x88)
        )


# ---------- helpers ----------


def _centered(
    document: Document,
    text: str,
    *,
    size: int,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor | None = None,
) -> None:
    p = document.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    r = p.add_run(text)
    r.bold = bold
    r.italic = italic
    r.font.size = Pt(size)
    if color is not None:
        r.font.color.rgb = color


def _spacer(document: Document, n_blank_lines: int) -> None:
    for _ in range(n_blank_lines):
        p = document.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
