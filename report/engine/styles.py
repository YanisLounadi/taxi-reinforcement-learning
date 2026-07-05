"""Apply the mandated format to a fresh python-docx Document.

Configures Normal (TNR 12, 1.5, justified), Heading 1-4, Quote, Caption,
List Bullet, the Code paragraph style for command outputs, plus A4 page
geometry, fr-FR language default and auto-refresh of Word fields.
"""

from __future__ import annotations

from docx import Document
from docx.document import Document as DocumentCls
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from engine import theme
from engine.config import (
    CODE_FONT_NAME,
    CODE_FONT_SIZE_PT,
    FONT_NAME,
    FONT_SIZE_PT,
    LINE_SPACING,
    PAGE_HEIGHT_CM,
    PAGE_MARGIN_CM,
    PAGE_WIDTH_CM,
)

HEADING_SIZES_PT = {
    1: 26,  # scenario / chapter title — centered, accent, bottom border
    2: 15,  # section — accent, thin bottom border
    3: 13,  # sub-section — bold black
    4: 12,  # rare — bold black
}


def _apply_full_font(style, font_name: str = FONT_NAME) -> None:
    """Force ascii/hAnsi/eastAsia/cs on the style so Word never falls back."""
    rpr = style.element.get_or_add_rPr()
    for child in list(rpr):
        if child.tag == qn("w:rFonts"):
            rpr.remove(child)
    r_fonts = rpr.makeelement(
        qn("w:rFonts"),
        {
            qn("w:ascii"): font_name,
            qn("w:hAnsi"): font_name,
            qn("w:eastAsia"): font_name,
            qn("w:cs"): font_name,
        },
    )
    rpr.append(r_fonts)


def _configure_normal(document: DocumentCls) -> None:
    normal = document.styles["Normal"]
    normal.font.name = FONT_NAME
    normal.font.size = Pt(FONT_SIZE_PT)
    _apply_full_font(normal)

    pf = normal.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    pf.line_spacing = LINE_SPACING
    pf.space_before = Pt(0)
    pf.space_after = Pt(6)


def _configure_heading(document: DocumentCls, level: int, size_pt: int) -> None:
    style = document.styles[f"Heading {level}"]
    style.font.name = FONT_NAME
    style.font.size = Pt(size_pt)
    style.font.bold = True
    _apply_full_font(style)

    pf = style.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    pf.line_spacing = LINE_SPACING
    pf.keep_with_next = True

    if level == 1:
        style.font.color.rgb = theme.ACCENT_RGB
        pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pf.space_before = Pt(0)
        pf.space_after = Pt(24)
    elif level == 2:
        style.font.color.rgb = theme.ACCENT_RGB
        pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pf.space_before = Pt(28)
        pf.space_after = Pt(10)
        style.element.append(
            theme.make_bottom_border(color_hex=theme.ACCENT_HEX, size=12, space=4)
        )
    elif level == 3:
        style.font.color.rgb = RGBColor(0x00, 0x00, 0x00)
        style.font.italic = False
        pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pf.space_before = Pt(14)
        pf.space_after = Pt(6)
    else:
        style.font.color.rgb = RGBColor(0x00, 0x00, 0x00)
        pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pf.space_before = Pt(10)
        pf.space_after = Pt(4)


def _configure_quote(document: DocumentCls) -> None:
    """Blockquote style: italic accent text with a left accent bar."""
    style = document.styles["Quote"]
    style.font.name = FONT_NAME
    style.font.size = Pt(13)
    style.font.italic = True
    style.font.color.rgb = theme.ACCENT_RGB
    _apply_full_font(style)
    pf = style.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    pf.line_spacing = LINE_SPACING
    pf.left_indent = Cm(1.5)
    pf.right_indent = Cm(1.0)
    pf.space_before = Pt(12)
    pf.space_after = Pt(12)
    style.element.append(
        theme.make_left_border(color_hex=theme.ACCENT_HEX, size=24, space=10)
    )


def _configure_caption(document: DocumentCls) -> None:
    if "Caption" not in document.styles:
        return
    style = document.styles["Caption"]
    style.font.name = FONT_NAME
    style.font.size = Pt(10)
    style.font.italic = False
    style.font.color.rgb = RGBColor.from_string(theme.GRAY_CAPTION_HEX)
    _apply_full_font(style)
    pf = style.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    pf.line_spacing = 1.15
    pf.space_before = Pt(4)
    pf.space_after = Pt(12)


def _configure_list_bullet(document: DocumentCls) -> None:
    try:
        style = document.styles["List Bullet"]
    except KeyError:
        return
    style.font.name = FONT_NAME
    style.font.size = Pt(FONT_SIZE_PT)
    _apply_full_font(style)
    pf = style.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    pf.line_spacing = LINE_SPACING
    pf.space_before = Pt(0)
    pf.space_after = Pt(3)


def _ensure_style(document: DocumentCls, name: str, style_type=WD_STYLE_TYPE.PARAGRAPH):
    """Return an existing style or create a new paragraph style."""
    try:
        return document.styles[name]
    except KeyError:
        return document.styles.add_style(name, style_type)


def _configure_code(document: DocumentCls) -> None:
    """Paragraph style for fenced code blocks / command outputs.

    Consolas 9 pt (Word substitutes Courier New when Consolas is absent),
    LEFT aligned (never justified), single spacing, light grey background
    with a thin box border, kept together across pages.
    """
    style = _ensure_style(document, "Code")
    style.base_style = document.styles["Normal"]
    style.font.name = CODE_FONT_NAME
    style.font.size = Pt(CODE_FONT_SIZE_PT)
    _apply_full_font(style, CODE_FONT_NAME)

    pf = style.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf.line_spacing_rule = WD_LINE_SPACING.SINGLE
    pf.space_before = Pt(6)
    pf.space_after = Pt(6)
    pf.left_indent = Cm(0.25)
    pf.right_indent = Cm(0.25)
    pf.keep_together = True

    ppr = style.element.get_or_add_pPr()
    theme.set_shading(ppr, theme.CODE_BG_HEX)
    ppr.append(theme.make_box_border(color_hex=theme.CODE_BORDER_HEX, size=4, space=4))


def _configure_page_layout(document: DocumentCls) -> None:
    for section in document.sections:
        section.page_width = Cm(PAGE_WIDTH_CM)
        section.page_height = Cm(PAGE_HEIGHT_CM)
        section.top_margin = Cm(PAGE_MARGIN_CM)
        section.bottom_margin = Cm(PAGE_MARGIN_CM)
        section.left_margin = Cm(PAGE_MARGIN_CM)
        section.right_margin = Cm(PAGE_MARGIN_CM)


def _set_document_language(document: DocumentCls, lang: str) -> None:
    styles_element = document.styles.element
    doc_defaults = styles_element.find(qn("w:docDefaults"))
    if doc_defaults is None:
        return
    rpr_default = doc_defaults.find(qn("w:rPrDefault"))
    if rpr_default is None:
        return
    rpr = rpr_default.find(qn("w:rPr"))
    if rpr is None:
        rpr = rpr_default.makeelement(qn("w:rPr"), {})
        rpr_default.append(rpr)
    for child in list(rpr):
        if child.tag == qn("w:lang"):
            rpr.remove(child)
    lang_el = rpr.makeelement(
        qn("w:lang"),
        {qn("w:val"): lang, qn("w:eastAsia"): lang, qn("w:bidi"): lang},
    )
    rpr.append(lang_el)


def _set_auto_update_fields(document: DocumentCls) -> None:
    """Ensure Word refreshes all fields (incl. TOC) on document open."""
    settings_el = document.settings.element
    for child in list(settings_el):
        if child.tag == qn("w:updateFields"):
            settings_el.remove(child)
    update = OxmlElement("w:updateFields")
    update.set(qn("w:val"), "true")
    settings_el.append(update)


def new_document() -> DocumentCls:
    document = Document()
    _configure_normal(document)
    for level, size in HEADING_SIZES_PT.items():
        _configure_heading(document, level, size)
    _configure_quote(document)
    _configure_caption(document)
    _configure_list_bullet(document)
    _configure_code(document)
    _configure_page_layout(document)
    _set_document_language(document, "fr-FR")
    _set_auto_update_fields(document)
    return document
