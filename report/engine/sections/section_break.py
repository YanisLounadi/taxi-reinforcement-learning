"""Section break between the front matter (cover + sommaire) and the body.

Splits the document into two Word sections so the body can have its own
header (running chapter title via STYLEREF), footer (centered arabic page
number) and its own pagination starting at 1.
"""

from __future__ import annotations

from dataclasses import dataclass

from docx.document import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from engine import config, theme


@dataclass
class BodySectionBreak:
    """Starts a new Word section for the body of the report.

    Must be inserted in the manifest between the TOC and the first
    markdown section. Configures the body header/footer and restarts
    page numbering at 1.
    """

    key: str = "section_break_body"

    def render(self, document: Document) -> None:
        new_section = document.add_section(WD_SECTION.NEW_PAGE)
        # inherit page geometry from the first section
        new_section.page_width = Cm(config.PAGE_WIDTH_CM)
        new_section.page_height = Cm(config.PAGE_HEIGHT_CM)
        new_section.top_margin = Cm(config.PAGE_MARGIN_CM)
        new_section.bottom_margin = Cm(config.PAGE_MARGIN_CM)
        new_section.left_margin = Cm(config.PAGE_MARGIN_CM)
        new_section.right_margin = Cm(config.PAGE_MARGIN_CM)

        _set_page_numbering_start(new_section, start=1)

        # The front-matter section enables `<w:titlePg/>` so the cover has
        # its own (empty) header/footer. add_section inherits that flag —
        # clear it so every body page gets the running header & page number.
        new_section.different_first_page_header_footer = False

        new_section.header.is_linked_to_previous = False
        new_section.footer.is_linked_to_previous = False
        _install_running_header(new_section)
        _install_page_number_footer(new_section)


# ---------- helpers ----------


def _set_page_numbering_start(section, start: int, fmt: str = "decimal") -> None:
    """Insert <w:pgNumType> into the section's sectPr."""
    sectPr = section._sectPr
    for child in list(sectPr):
        if child.tag == qn("w:pgNumType"):
            sectPr.remove(child)
    pg = OxmlElement("w:pgNumType")
    pg.set(qn("w:fmt"), fmt)
    pg.set(qn("w:start"), str(start))
    sectPr.append(pg)


def _install_running_header(section) -> None:
    """Header: static text left + STYLEREF 1 (current chapter) right,
    underlined by a thin accent border.
    """
    header = section.header
    if header.paragraphs:
        paragraph = header.paragraphs[0]
        for r in list(paragraph.runs):
            r._element.getparent().remove(r._element)
    else:
        paragraph = header.add_paragraph()

    # One right-aligned tab stop at the right margin.
    right_tab_cm = config.PAGE_WIDTH_CM - 2 * config.PAGE_MARGIN_CM
    paragraph.paragraph_format.tab_stops.add_tab_stop(
        Cm(right_tab_cm), WD_TAB_ALIGNMENT.RIGHT
    )

    run_left = paragraph.add_run(config.HEADER_LEFT)
    run_left.font.size = Pt(9)
    run_left.font.color.rgb = RGBColor(0x55, 0x55, 0x55)

    tab_run = paragraph.add_run()
    tab_run._element.append(OxmlElement("w:tab"))

    # Right text: STYLEREF of the outline level 1 (nearest Heading 1),
    # locale-independent across French and English Word installs.
    _insert_styleref_field(paragraph, level=1)

    theme.apply_pPr_element(
        paragraph,
        theme.make_bottom_border(color_hex=theme.ACCENT_HEX, size=4, space=2),
    )


def _install_page_number_footer(section) -> None:
    footer = section.footer
    if footer.paragraphs:
        paragraph = footer.paragraphs[0]
        for r in list(paragraph.runs):
            r._element.getparent().remove(r._element)
    else:
        paragraph = footer.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _insert_page_field(paragraph)


# ---------- field injection ----------


def _insert_page_field(paragraph) -> None:
    """Insert a { PAGE } field rendered as the current page number."""
    run = paragraph.add_run()
    run.font.size = Pt(10)
    run.font.color.rgb = theme.ACCENT_RGB
    run.bold = True

    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    begin.set(qn("w:dirty"), "true")
    run._element.append(begin)

    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    run._element.append(instr)

    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    run._element.append(separate)

    t = OxmlElement("w:t")
    t.text = "1"
    run._element.append(t)

    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._element.append(end)


def _insert_styleref_field(paragraph, level: int = 1) -> None:
    """Insert a { STYLEREF <level> \\* MERGEFORMAT } field.

    Word resolves this to the text of the nearest Heading <level>
    paragraph. Referencing by outline level number (rather than the
    style name) is robust across Word locales.
    """
    run = paragraph.add_run()
    run.font.size = Pt(9)
    run.italic = True
    run.font.color.rgb = theme.ACCENT_RGB

    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    begin.set(qn("w:dirty"), "true")
    run._element.append(begin)

    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = f" STYLEREF {level} \\* MERGEFORMAT "
    run._element.append(instr)

    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    run._element.append(separate)

    t = OxmlElement("w:t")
    t.text = " "
    run._element.append(t)

    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._element.append(end)
