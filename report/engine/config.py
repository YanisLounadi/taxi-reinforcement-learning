"""Configuration constants for the T-AIA-902 report engine.

Format: Times New Roman 12, line-spacing 1.5, justified, A4, French.
"""

from __future__ import annotations

from pathlib import Path

# ---------- Paths ----------

# report/ — parent of the engine package. Markdown image paths (e.g.
# `figures/benchmark_convergence.png`) resolve relative to this root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONTENT_DIR = PROJECT_ROOT / "content"
FIGURES_DIR = PROJECT_ROOT / "figures"
BUILD_DIR = PROJECT_ROOT / "build"

# ---------- Output ----------

FINAL_DOCX_NAME = "report.docx"

# ---------- Typography ----------

FONT_NAME = "Times New Roman"
FONT_SIZE_PT = 12
LINE_SPACING = 1.5  # multi-line factor

CODE_FONT_NAME = "Consolas"  # Word substitutes Courier New if unavailable
CODE_FONT_SIZE_PT = 9

# ---------- Page layout (A4) ----------

PAGE_MARGIN_CM = 2.5
PAGE_WIDTH_CM = 21.0
PAGE_HEIGHT_CM = 29.7

# Usable width for figures (content area)
CONTENT_WIDTH_CM = PAGE_WIDTH_CM - 2 * PAGE_MARGIN_CM  # 16.0 cm

# ---------- Metadata ----------

TITLE = "Apprentissage par Renforcement sur Taxi-v3"
SUBTITLE = "Du hasard au deep RL — Monte Carlo, SARSA, Q-Learning, DQN"
# Membres du groupe PAR_13.
AUTHORS = "Yanis LOUNADI, Jean GOUTTIER, Mickael PAYAN, Alexis MONTCULIER, Arman YIGIT"
MODULE = "T-AIA-902 — Epitech"
PUBLICATION_DATE = "Juillet 2026"
# Discreet mention at the bottom of the cover page.
COVER_MENTION = "Groupe PAR_13 — Résultats reproductibles (run 2026-07-03_official_v2)"

# Short label for the body running header (left side).
HEADER_LEFT = "T-AIA-902"

# Whether each H1 starts on a fresh page. Kept off: the 10-page
# budget wants a continuous flow.
H1_PAGE_BREAK = False
