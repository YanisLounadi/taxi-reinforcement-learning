"""Generic section backed by a single markdown file in content/."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

from docx.document import Document

from engine.md_to_docx import render_markdown


@dataclass
class MarkdownSection:
    """Reads a markdown file and renders it into the document.

    A missing source file is NOT fatal: a warning is printed and the
    section is skipped, so the report can be built while content files
    are still being written.
    """

    key: str
    source: Path

    def render(self, document: Document) -> None:
        if not self.source.exists():
            print(
                f"[warn] section '{self.key}': fichier manquant "
                f"({self.source}) — section sautée",
                file=sys.stderr,
            )
            return
        text = self.source.read_text(encoding="utf-8")
        render_markdown(document, text)
