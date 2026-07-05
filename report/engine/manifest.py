"""Canonical ordering of the report sections.

The orchestrator iterates this list in order; nothing else decides the
document structure. Adding or removing a section means editing this file.

Missing content files do not break the build: MarkdownSection prints a
warning and skips itself at render time.
"""

from __future__ import annotations

from engine import config
from engine.sections.base import Section
from engine.sections.cover import CoverSection
from engine.sections.markdown_section import MarkdownSection
from engine.sections.section_break import BodySectionBreak
from engine.sections.toc import TOCSection

# (key, filename in content/) — body order.
_CONTENT_FILES: list[tuple[str, str]] = [
    ("probleme", "00_probleme.md"),
    ("algorithmes", "01_algorithmes.md"),
    ("protocole", "02_protocole.md"),
    ("resultats", "03_resultats.md"),
    ("hyperparametres", "04_hyperparametres.md"),
    ("variance_dqn", "05_variance_dqn.md"),
    ("swimmer", "06_swimmer.md"),
    ("conclusion", "07_conclusion.md"),
]


def build_manifest() -> list[Section]:
    """Return the sections in the order they appear in the final document."""
    sections: list[Section] = [
        CoverSection(),
        TOCSection(),
        BodySectionBreak(),
    ]
    for key, filename in _CONTENT_FILES:
        sections.append(MarkdownSection(key=key, source=config.CONTENT_DIR / filename))
    return sections
