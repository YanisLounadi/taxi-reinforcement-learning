"""Sommaire — renders a Word TOC field that auto-refreshes on open.

Because we inject `<w:updateFields w:val="true"/>` in settings.xml
(see engine/styles.py), Word refreshes all fields the first time the
document is opened — the user doesn't need to press F9.
"""

from __future__ import annotations

from dataclasses import dataclass

from docx.document import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt

from engine import theme


@dataclass
class TOCSection:
    key: str = "sommaire"

    def render(self, document: Document) -> None:
        # Title styled like the other top headings but NOT using the
        # Heading 1 style — otherwise "Sommaire" would appear as an
        # entry of the sommaire itself.
        title = document.add_paragraph()
        title.alignment = WD_ALIGN_PARAGRAPH.CENTER
        title.paragraph_format.page_break_before = True
        title.paragraph_format.space_before = Pt(0)
        title.paragraph_format.space_after = Pt(24)
        run = title.add_run("Sommaire")
        run.bold = True
        run.font.size = Pt(26)
        run.font.color.rgb = theme.ACCENT_RGB
        theme.apply_pPr_element(
            title,
            theme.make_bottom_border(color_hex=theme.ACCENT_HEX, size=8, space=4),
        )

        # TOC field. Word resolves it to a live sommaire on open.
        toc_paragraph = document.add_paragraph()
        run = toc_paragraph.add_run()
        _inject_toc_field(run)


def _inject_toc_field(run) -> None:
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    fld_begin.set(qn("w:dirty"), "true")  # mark as needing refresh
    run._element.append(fld_begin)

    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    # \o "1-3": include Heading 1-3
    # \h       : make entries hyperlinks
    # \z       : hide tab leader in Web view
    # \u       : use the applied outline level
    instr.text = r'TOC \o "1-3" \h \z \u'
    run._element.append(instr)

    fld_separate = OxmlElement("w:fldChar")
    fld_separate.set(qn("w:fldCharType"), "separate")
    run._element.append(fld_separate)

    # Placeholder shown before Word refreshes the field.
    t = OxmlElement("w:t")
    t.text = "Sommaire généré à l'ouverture du document."
    run._element.append(t)

    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._element.append(fld_end)
