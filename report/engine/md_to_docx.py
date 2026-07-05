"""Render a markdown document into a python-docx Document.

Uses markdown-it-py to produce a flat token stream, then walks the tokens
with a small state machine that pushes a paragraph for each block element
and accumulates inline style flags (bold/italic/code/link) into runs.

Supported markdown: headings H1-H4, paragraphs, strong/em/strikethrough,
inline code, links, bullet & ordered lists, blockquotes, GFM tables,
fenced code blocks (rendered as boxed monospace "Code" paragraphs), and
block-level images rendered as centered figures with captions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from markdown_it import MarkdownIt
from markdown_it.token import Token

from engine import config, theme

if TYPE_CHECKING:
    from docx.document import Document
    from docx.text.paragraph import Paragraph


# H3 numeric prefix like "1.1.1. " or "2.3. " — coloured in accent so the
# numbering reads as a discreet visual marker on otherwise black headings.
_NUMBERED_PREFIX_RE = re.compile(r"^(\d+(?:\.\d+)*\.\s+)")

# Cached markdown-it parser — thread-safe for read-only parse.
_MD = MarkdownIt("commonmark", {"typographer": False}).enable(
    ["strikethrough", "table"]
)


@dataclass
class InlineCtx:
    """Accumulates inline formatting flags while walking a token's children."""

    bold: bool = False
    italic: bool = False
    code: bool = False
    link_href: str | None = None


# ---------- public API ----------


def render_markdown(document: "Document", markdown_text: str) -> None:
    """Parse markdown_text and append its content to `document`."""
    tokens = _MD.parse(markdown_text)
    _walk(document, tokens)
    _maybe_drop_trailing_empty(document)


# ---------- walker ----------


@dataclass
class _WalkState:
    in_list: int = 0  # depth of nested lists (0 = no list)
    in_blockquote: int = 0


def _walk(document: "Document", tokens: list[Token]) -> None:
    state = _WalkState()
    i = 0
    while i < len(tokens):
        i = _dispatch(document, tokens, i, tokens[i], state)


def _dispatch(
    document: "Document",
    tokens: list[Token],
    i: int,
    tok: Token,
    state: _WalkState,
) -> int:
    t = tok.type
    if t == "heading_open":
        return _handle_heading(document, tokens, i)
    if t == "paragraph_open":
        return _handle_paragraph(document, tokens, i, state)
    if t in ("bullet_list_open", "ordered_list_open"):
        state.in_list += 1
        return i + 1
    if t in ("bullet_list_close", "ordered_list_close"):
        state.in_list = max(0, state.in_list - 1)
        return i + 1
    if t == "blockquote_open":
        state.in_blockquote += 1
        return i + 1
    if t == "blockquote_close":
        state.in_blockquote = max(0, state.in_blockquote - 1)
        return i + 1
    if t == "hr":
        _emit_rule(document)
        return i + 1
    if t in ("fence", "code_block"):
        _handle_code_block(document, tok)
        return i + 1
    if t == "table_open":
        return _handle_table(document, tokens, i)
    # list_item_open/close and unknown block tokens: skip.
    return i + 1


# ---------- handlers ----------


def _handle_heading(document: "Document", tokens: list[Token], i: int) -> int:
    open_tok = tokens[i]
    inline_tok = tokens[i + 1]
    level = min(max(int(open_tok.tag[1]), 1), 4)  # h1 -> 1 ... cap at 4

    if level == 1:
        h1 = document.add_paragraph(style="Heading 1")
        h1.paragraph_format.page_break_before = config.H1_PAGE_BREAK
        _render_inline(h1, inline_tok, InlineCtx())
        theme.apply_pPr_element(
            h1, theme.make_bottom_border(color_hex=theme.ACCENT_HEX, size=8, space=4)
        )
        return i + 3

    paragraph = document.add_paragraph(style=f"Heading {level}")
    # H3 with a numeric prefix: render the prefix in accent colour so the
    # numbering acts as a visual marker on a black heading.
    if level == 3:
        plain = _inline_plain_text(inline_tok)
        prefix_match = _NUMBERED_PREFIX_RE.match(plain)
        if prefix_match:
            prefix_run = paragraph.add_run(prefix_match.group(1))
            prefix_run.font.color.rgb = theme.ACCENT_RGB
            rest = plain[len(prefix_match.group(1)) :]
            if rest:
                paragraph.add_run(rest)
            return i + 3
    _render_inline(paragraph, inline_tok, InlineCtx())
    return i + 3


def _emit_rule(document: "Document") -> None:
    """Render markdown `---` as a thin centered grey rule."""
    p = document.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(10)
    theme.apply_pPr_element(
        p, theme.make_bottom_border(color_hex=theme.GRAY_RULE_HEX, size=4, space=1)
    )


def _handle_paragraph(
    document: "Document",
    tokens: list[Token],
    i: int,
    state: _WalkState,
) -> int:
    inline_tok = tokens[i + 1]

    # A paragraph that contains nothing but a markdown image becomes a
    # block-level figure with a caption built from the alt text.
    if state.in_list == 0 and state.in_blockquote == 0:
        image_tok = _extract_lone_image(inline_tok)
        if image_tok is not None:
            _emit_block_figure(document, image_tok)
            return i + 3

    if state.in_list > 0:
        style = "List Bullet"
    elif state.in_blockquote > 0:
        style = "Quote"
    else:
        style = "Normal"

    paragraph = document.add_paragraph(style=style)
    _render_inline(paragraph, inline_tok, InlineCtx())
    return i + 3


def _extract_lone_image(inline_tok: Token) -> Token | None:
    """Return the single image token if `inline_tok` contains only it
    (modulo whitespace), else None.
    """
    children = inline_tok.children or []
    significant: list[Token] = []
    for child in children:
        if child.type in ("text", "softbreak") and not (child.content or "").strip():
            continue
        significant.append(child)
    if len(significant) == 1 and significant[0].type == "image":
        return significant[0]
    return None


def _emit_block_figure(document: "Document", image_tok: Token) -> None:
    """Emit a centered figure for a block-level markdown image.

    `src` resolves relative to `config.PROJECT_ROOT` (the report/ folder).
    Alt text becomes the caption beneath the image. If the file is missing,
    a labelled placeholder paragraph is emitted instead so the build never
    silently drops a referenced asset.
    """
    from pathlib import Path

    attrs = dict(image_tok.attrs or {})
    src = attrs.get("src") or ""
    if not src:
        return
    img_path = Path(src)
    if not img_path.is_absolute():
        img_path = (config.PROJECT_ROOT / src).resolve()
    caption = (image_tok.content or "").strip()

    if not img_path.exists():
        p = document.add_paragraph(style="Quote")
        run = p.add_run(f"[image manquante : {src}]")
        run.bold = True
        run.font.size = Pt(11)
        return

    width_cm = _fit_figure_width_cm(img_path)

    p = document.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(str(img_path), width=Cm(width_cm))

    if caption:
        cap = document.add_paragraph(style="Caption")
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        # Parse caption as markdown inline so *italic*, `code` etc. render.
        inline_tokens = _MD.parseInline(caption)
        if inline_tokens and inline_tokens[0].children is not None:
            _render_inline(cap, inline_tokens[0], InlineCtx())
        else:
            cap.add_run(caption)


_MAX_FIGURE_HEIGHT_CM = 22.0


def _fit_figure_width_cm(img_path) -> float:
    """Return the embed width in cm, capped so rendered height ≤ 22 cm.

    Falls back to the default content width if Pillow is missing or the
    image header cannot be read — better a tall figure than a crash.
    """
    default_w = config.CONTENT_WIDTH_CM
    try:
        from PIL import Image  # type: ignore

        with Image.open(img_path) as im:
            px_w, px_h = im.size
    except Exception:  # noqa: BLE001
        return default_w

    if px_w <= 0 or px_h <= 0:
        return default_w

    natural_height_cm = default_w * (px_h / px_w)
    if natural_height_cm <= _MAX_FIGURE_HEIGHT_CM:
        return default_w
    return _MAX_FIGURE_HEIGHT_CM * (px_w / px_h)


def _handle_table(document: "Document", tokens: list[Token], i: int) -> int:
    """Render a GFM table into a Word table with the header row shaded
    in the accent colour with white bold text.
    """
    rows: list[list[Token | None]] = []
    in_header = False
    header_row_indices: list[int] = []
    current_row: list[Token | None] | None = None

    j = i + 1
    while j < len(tokens) and tokens[j].type != "table_close":
        tt = tokens[j].type
        if tt == "thead_open":
            in_header = True
        elif tt == "thead_close":
            in_header = False
        elif tt == "tr_open":
            current_row = []
        elif tt == "tr_close":
            if current_row is not None:
                rows.append(current_row)
                if in_header:
                    header_row_indices.append(len(rows) - 1)
                current_row = None
        elif tt in ("th_open", "td_open"):
            inline_tok = tokens[j + 1] if j + 1 < len(tokens) else None
            if inline_tok is not None and inline_tok.type != "inline":
                inline_tok = None
            if current_row is not None:
                current_row.append(inline_tok)
        j += 1

    if not rows:
        return j + 1

    n_cols = max(len(r) for r in rows)
    table = document.add_table(rows=len(rows), cols=n_cols)
    table.style = "Table Grid"
    table.autofit = True

    for ri, row_cells in enumerate(rows):
        is_header = ri in header_row_indices
        for ci in range(n_cols):
            cell = table.cell(ri, ci)
            cell.paragraphs[0].text = ""
            paragraph = cell.paragraphs[0]
            ctx = InlineCtx(bold=is_header)
            inline_tok = row_cells[ci] if ci < len(row_cells) else None
            if inline_tok is not None:
                _render_inline(paragraph, inline_tok, ctx)
            if is_header:
                _shade_cell(cell, theme.ACCENT_HEX)
                for run in paragraph.runs:
                    run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
                    run.bold = True

    # Small bottom margin after the table.
    document.add_paragraph()
    return j + 1


def _shade_cell(cell, hex_color: str) -> None:
    """Apply a solid background shading to a Word table cell."""
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color.lstrip("#"))
    tc_pr.append(shd)


def _handle_code_block(document: "Document", tok: Token) -> None:
    """Render a fenced/indented code block as ONE 'Code'-styled paragraph.

    One run per line, lines separated by <w:br/> so command outputs
    (tshark, volatility…) keep their exact line breaks. `tok.info`
    (the fence language) is ignored, content is never truncated.
    """
    paragraph = document.add_paragraph(style="Code")
    lines = tok.content.rstrip("\n").split("\n")
    for idx, line in enumerate(lines):
        run = paragraph.add_run()
        if idx > 0:
            run._element.append(OxmlElement("w:br"))
        t = OxmlElement("w:t")
        t.set(qn("xml:space"), "preserve")
        t.text = line
        run._element.append(t)


# ---------- inline ----------


def _render_inline(paragraph: "Paragraph", inline_tok: Token, ctx: InlineCtx) -> None:
    """Walk the children of an inline token and emit runs on `paragraph`."""
    children = inline_tok.children or []
    stack: list[InlineCtx] = [ctx]

    for child in children:
        top = stack[-1]
        t = child.type
        if t == "text":
            _add_run(paragraph, child.content, top)
        elif t == "softbreak":
            _add_run(paragraph, " ", top)
        elif t == "hardbreak":
            run = paragraph.add_run()
            run._element.append(OxmlElement("w:br"))
        elif t == "strong_open":
            stack.append(
                InlineCtx(
                    bold=True,
                    italic=top.italic,
                    code=top.code,
                    link_href=top.link_href,
                )
            )
        elif t == "em_open":
            stack.append(
                InlineCtx(
                    bold=top.bold,
                    italic=True,
                    code=top.code,
                    link_href=top.link_href,
                )
            )
        elif t == "s_open":
            stack.append(
                InlineCtx(
                    bold=top.bold,
                    italic=top.italic,
                    code=top.code,
                    link_href=top.link_href,
                )
            )
        elif t in ("strong_close", "em_close", "s_close", "link_close"):
            if len(stack) > 1:
                stack.pop()
        elif t == "code_inline":
            _add_run(
                paragraph,
                child.content,
                InlineCtx(
                    bold=top.bold,
                    italic=top.italic,
                    code=True,
                    link_href=top.link_href,
                ),
            )
        elif t == "link_open":
            href = dict(child.attrs).get("href")
            stack.append(
                InlineCtx(
                    bold=top.bold,
                    italic=top.italic,
                    code=top.code,
                    link_href=href,
                )
            )
        elif t == "image":
            # Inline images are rare here; render alt text as fallback.
            alt = child.content
            if alt:
                _add_run(paragraph, f"[image: {alt}]", top)
        # Unknown inline types: silently ignore.


def _add_run(paragraph: "Paragraph", text: str, ctx: InlineCtx) -> None:
    if not text:
        return
    if ctx.link_href:
        _add_hyperlink(paragraph, text, ctx.link_href, ctx)
        return
    run = paragraph.add_run(text)
    run.bold = ctx.bold
    run.italic = ctx.italic
    if ctx.code:
        _force_monospace(run)


def _force_monospace(run) -> None:
    """Inline code: monospace runs, NO paragraph background."""
    run.font.name = config.CODE_FONT_NAME
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(attr), config.CODE_FONT_NAME)
    # Slightly smaller, same line-height impact as surrounding TNR 12.
    run.font.size = Pt(11)


def _add_hyperlink(paragraph: "Paragraph", text: str, url: str, ctx: InlineCtx) -> None:
    """Insert a clickable hyperlink at the end of `paragraph`."""
    part = paragraph.part
    rel_id = part.relate_to(
        url,
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
        is_external=True,
    )
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), rel_id)

    new_run = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    # Blue + underline to mimic Word's default Hyperlink style.
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "0563C1")
    rpr.append(color)
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    rpr.append(underline)
    if ctx.bold:
        rpr.append(OxmlElement("w:b"))
    if ctx.italic:
        rpr.append(OxmlElement("w:i"))
    new_run.append(rpr)

    text_el = OxmlElement("w:t")
    text_el.text = text
    text_el.set(qn("xml:space"), "preserve")
    new_run.append(text_el)
    hyperlink.append(new_run)
    paragraph._p.append(hyperlink)


# ---------- helpers ----------


def _inline_plain_text(inline_tok: Token) -> str:
    """Flatten an inline token to its visible text (ignoring formatting)."""
    parts: list[str] = []
    for child in inline_tok.children or []:
        if child.type in ("text", "code_inline"):
            parts.append(child.content)
        elif child.type in ("softbreak", "hardbreak"):
            parts.append(" ")
    return "".join(parts).strip()


def _maybe_drop_trailing_empty(document: "Document") -> None:
    """Remove trailing empty paragraphs to avoid a dangling blank page."""
    while (
        document.paragraphs
        and not document.paragraphs[-1].text.strip()
        and document.paragraphs[-1].style.name == "Normal"
    ):
        p = document.paragraphs[-1]._element
        p.getparent().remove(p)
