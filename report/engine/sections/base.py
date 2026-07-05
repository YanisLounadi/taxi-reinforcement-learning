"""Section = a renderable unit of the report.

Every piece of the report (cover, TOC, each markdown chapter) implements
this protocol so the orchestrator can render them in sequence.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from docx.document import Document


@runtime_checkable
class Section(Protocol):
    """Anything that can be rendered into a Document."""

    key: str  # stable id, e.g. "lockdown", "toc"

    def render(self, document: Document) -> None: ...
