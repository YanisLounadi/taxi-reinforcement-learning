#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["python-pptx>=1.0.2"]
# ///
"""Deck de soutenance T-AIA-902 (Taxi-v3 RL).

Design : fond blanc, bleu Epitech, accent corail, une idée par slide.
Les démos GUI sont intégrées au fil du deck via des intercalaires DEMO ;
la slide qui suit chaque démo contient le visuel de secours.

Usage : uv run presentation/build_pptx.py
Sortie : presentation/soutenance.pptx
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

# --- Charte -----------------------------------------------------------------
BLUE = RGBColor(0x00, 0x32, 0xA0)
BLUE_SOFT = RGBColor(0x4A, 0x6B, 0xC8)
CORAL = RGBColor(0xE0, 0x55, 0x44)
INK = RGBColor(0x18, 0x1A, 0x22)
GRAY = RGBColor(0x6B, 0x72, 0x80)
FAINT = RGBColor(0x9A, 0xA1, 0xAD)
LINE = RGBColor(0xE2, 0xE6, 0xEC)
TINT = RGBColor(0xEE, 0xF2, 0xFB)
CORAL_TINT = RGBColor(0xFC, 0xEA, 0xE6)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Helvetica Neue"

SW, SH = Inches(13.333), Inches(7.5)
ML, MR = Inches(0.92), Inches(0.92)
CW = Inches(13.333 - 1.84)
EY_Y = Inches(0.62)
H_Y = Inches(1.18)
FIGURES = Path(__file__).parent / "figures"


# --- Primitives ---------------------------------------------------------------
def _tf(slide, x, y, w, h, anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(x, y, w, h)
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, 0)
    return tf


def line(
    tf,
    s,
    *,
    size,
    color=INK,
    bold=False,
    italic=False,
    spc=None,
    align=PP_ALIGN.LEFT,
    sb=None,
    sa=None,
    ls=None,
    first=False,
    font=FONT,
):
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.alignment = align
    if sb is not None:
        p.space_before = Pt(sb)
    if sa is not None:
        p.space_after = Pt(sa)
    if ls is not None:
        p.line_spacing = ls
    r = p.add_run()
    r.text = s
    f = r.font
    f.size, f.bold, f.italic, f.name = Pt(size), bold, italic, font
    f.color.rgb = color
    if spc is not None:
        r._r.get_or_add_rPr().set("spc", str(int(spc * 100)))
    return p


def rect(slide, x, y, w, h, *, fill=None, ln=None, lw=1.0):
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, w, h)
    sh.shadow.inherit = False
    if fill is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
    if ln is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = ln
        sh.line.width = Pt(lw)
    return sh


def card(slide, x, y, w, h, *, fill, border=None):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h)
    sh.shadow.inherit = False
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    if border:
        sh.line.color.rgb = border
        sh.line.width = Pt(1)
    else:
        sh.line.fill.background()
    try:
        sh.adjustments[0] = 0.07
    except Exception:
        pass
    return sh


def rule(slide, x, y, w, color=CORAL, h=Inches(0.035)):
    return rect(slide, x, y, w, h, fill=color)


def eyebrow(slide, s, color=CORAL):
    tf = _tf(slide, ML, EY_Y, CW, Inches(0.3))
    line(tf, s.upper(), size=11.5, color=color, bold=True, spc=2.2, first=True)


def headline(slide, s, *, color=INK, size=32, y=H_Y, w=None):
    tf = _tf(slide, ML, y, w or CW, Inches(1.0))
    line(tf, s, size=size, color=color, bold=True, ls=1.02, first=True)
    rule(slide, ML, y + Inches(0.86), Inches(0.62))


def footer(slide, n):
    tf = _tf(slide, ML, Inches(7.02), CW, Inches(0.3))
    line(
        tf,
        "T-AIA-902  ·  Taxi-v3 RL  ·  Groupe PAR_13",
        size=8.5,
        color=FAINT,
        spc=0.5,
        first=True,
    )
    tf2 = _tf(slide, SW - MR - Inches(0.6), Inches(7.02), Inches(0.6), Inches(0.3))
    line(
        tf2, f"{n:02d}", size=9, color=BLUE, bold=True, align=PP_ALIGN.RIGHT, first=True
    )
    logo = FIGURES / "epitech_logo.png"
    if logo.exists():
        slide.shapes.add_picture(
            str(logo), SW - MR - Inches(1.15), Inches(0.5), width=Inches(1.15)
        )


def stat_row(slide, y, stats, *, w=CW, x=ML, color=BLUE, big=32):
    n = len(stats)
    colw = w / n
    for i, (val, cap) in enumerate(stats):
        cx = x + colw * i
        if i:
            rect(
                slide,
                cx - Inches(0.01),
                y + Inches(0.06),
                Inches(0.012),
                Inches(0.82),
                fill=LINE,
            )
        tf = _tf(slide, cx + Inches(0.18), y, colw - Inches(0.24), Inches(1.1))
        line(tf, val, size=big, color=color, bold=True, first=True, ls=0.95)
        line(tf, cap, size=11, color=GRAY, sb=4, ls=1.05)


def blank(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def notes(slide, s):
    slide.notes_slide.notes_text_frame.text = s


def add_figure(slide, name, *, x=None, y=Inches(2.4), width=Inches(8.0)):
    p = FIGURES / name
    if not p.exists():
        tf = _tf(slide, ML, y, CW, Inches(0.5))
        line(
            tf,
            f"[figure manquante : {name}]",
            size=14,
            color=CORAL,
            bold=True,
            first=True,
        )
        return None
    if x is None:
        x = (SW - width) / 2
    pic = slide.shapes.add_picture(str(p), x, y, width=width)
    rect(slide, pic.left, pic.top, pic.width, pic.height, ln=LINE, lw=1)
    return pic


# --- Slides -------------------------------------------------------------------
def cover(prs):
    s = blank(prs)
    rule(s, ML, Inches(0.9), Inches(1.4), CORAL)
    tf = _tf(s, ML, Inches(1.15), CW, Inches(0.4))
    line(
        tf,
        "Soutenance T-AIA-902",
        size=12.5,
        color=GRAY,
        bold=True,
        spc=2.0,
        first=True,
    )
    tf = _tf(s, ML, Inches(2.15), Inches(11.4), Inches(2.0))
    line(
        tf,
        "Apprendre à conduire un taxi,",
        size=46,
        color=INK,
        bold=True,
        ls=0.98,
        first=True,
    )
    line(tf, "cinq algorithmes à la fois.", size=46, color=BLUE, bold=True, ls=0.98)
    tf = _tf(s, ML, Inches(4.35), Inches(11.0), Inches(0.7))
    line(
        tf,
        "Une baseline random, Monte Carlo, SARSA, Q-Learning et DQN "
        "sur Taxi-v3 : un protocole, des mesures, des verdicts.",
        size=15.5,
        color=GRAY,
        italic=True,
        first=True,
    )
    rule(s, ML, Inches(5.45), Inches(0.62), CORAL)
    tf = _tf(s, ML, Inches(5.7), Inches(11.4), Inches(1.2))
    line(
        tf,
        "Yanis Lounadi  ·  Jean Gouttier  ·  Mickael Payan  ·  "
        "Alexis Montculier  ·  Arman Yigit",
        size=15,
        color=INK,
        bold=True,
        first=True,
    )
    line(
        tf,
        "MSc Pro Epitech  ·  Groupe PAR_13  ·  Juillet 2026",
        size=12,
        color=GRAY,
        sb=4,
    )
    logo = FIGURES / "epitech_logo.png"
    if logo.exists():
        s.shapes.add_picture(
            str(logo), SW - MR - Inches(2.0), Inches(0.85), width=Inches(2.0)
        )
    notes(
        s,
        "YANIS. Affichée pendant l'installation du dashboard (à lancer "
        "AVANT de parler : uv run streamlit run "
        "src/taxi_driver/dashboard/app.py). Attaque : « On a appris à un "
        "taxi à conduire de cinq façons différentes. La question n'est "
        "pas laquelle marche : elles marchent presque toutes. La question "
        "est comment on le prouve. »",
    )


def demo_divider(prs, num, title, steps, backup):
    s = blank(prs)
    rect(s, 0, 0, SW, SH, fill=BLUE)
    tf = _tf(s, ML, Inches(1.35), CW, Inches(1.2))
    line(tf, f"DEMO {num}", size=64, color=BLUE_SOFT, bold=True, first=True)
    rule(s, ML, Inches(2.7), Inches(0.9), CORAL)
    tf = _tf(s, ML, Inches(2.95), CW, Inches(0.9))
    line(tf, title, size=32, color=WHITE, bold=True, first=True)
    tf = _tf(s, ML, Inches(3.95), Inches(10.6), Inches(2.4))
    for i, step in enumerate(steps):
        line(
            tf,
            f"{i + 1}.  {step}",
            size=17,
            color=RGBColor(0xC6, 0xD2, 0xF0),
            sb=(0 if i == 0 else 10),
            ls=1.15,
            first=(i == 0),
        )
    tf = _tf(s, ML, Inches(6.55), CW, Inches(0.5))
    line(tf, f"Plan B : {backup}", size=11.5, color=BLUE_SOFT, italic=True, first=True)
    return s


def closing(prs):
    s = blank(prs)
    rect(s, 0, 0, SW, SH, fill=BLUE)
    rule(s, ML, Inches(2.0), Inches(0.9), CORAL)
    tf = _tf(s, ML, Inches(2.3), Inches(11.6), Inches(2.2))
    line(
        tf,
        "Le bon algorithme dépend de l'environnement.",
        size=34,
        color=WHITE,
        bold=True,
        ls=1.08,
        first=True,
    )
    line(
        tf,
        "La bonne décision dépend de la mesure.",
        size=34,
        color=RGBColor(0xB9, 0xC8, 0xEC),
        bold=True,
        ls=1.08,
    )
    tf = _tf(s, ML, Inches(5.3), Inches(11.2), Inches(1.2))
    line(tf, "Merci. Des questions ?", size=20, color=WHITE, bold=True, first=True)
    line(
        tf,
        "Groupe PAR_13  ·  code, runs et rapport sur le dépôt",
        size=13,
        color=RGBColor(0xC6, 0xD2, 0xF0),
        sb=8,
    )
    notes(
        s,
        "JEAN conclut puis toute l'équipe pour les questions. Slides "
        "backup juste après pour l'archi, la convergence et les sweeps "
        "DQN.",
    )


# --- Deck ---------------------------------------------------------------------
def build():
    prs = Presentation()
    prs.slide_width, prs.slide_height = SW, SH
    n = [0]

    def nxt():
        n[0] += 1
        return n[0]

    # 1 : couverture
    cover(prs)
    nxt()

    # 2 : le problème en chiffres
    s = blank(prs)
    eyebrow(s, "Le problème")
    headline(s, "Taxi-v3 n'est pas résolvable par hasard")
    stat_row(
        s,
        Inches(3.1),
        [
            ("300", "états initiaux valides (25 cases × 4 dépôts × 3 dest.)"),
            ("−771,6", "reward moyen de l'agent aléatoire"),
            ("5,1 %", "de livraisons quand même, en errant 200 pas"),
            ("~13 pas", "l'optimal moyen à atteindre"),
        ],
    )
    tf = _tf(s, ML, Inches(5.35), CW, Inches(1.1))
    line(
        tf,
        "Le 5,1 % est déjà un résultat : avec la définition naïve du "
        "succès (reward > 0), il était invisible. Mesurer correctement "
        "commence dès la baseline.",
        size=15,
        color=INK,
        italic=True,
        ls=1.3,
        first=True,
    )
    footer(s, nxt())
    notes(
        s,
        "YANIS. Poser l'environnement en 20 secondes via les chiffres, "
        "pas de description de Gym. Pivot : « tout le reste de la "
        "soutenance consiste à passer de −771 à +8, et à le prouver. »",
    )

    # 3 : cinq agents, une chaîne de limites
    s = blank(prs)
    eyebrow(s, "Les algorithmes")
    headline(s, "Chaque agent répond à une limite du précédent")
    cols = [
        (
            "Monte Carlo",
            [
                "Apprend en fin d'épisode,",
                "sur le retour réel G.",
                "Sans biais, forte variance.",
            ],
        ),
        (
            "SARSA",
            [
                "Apprend à chaque pas (TD),",
                "cible = action jouée.",
                "On-policy.",
            ],
        ),
        (
            "Q-Learning",
            [
                "Même base tabulaire,",
                "cible = max des actions.",
                "Off-policy.",
            ],
        ),
        (
            "DQN",
            [
                "Réseau au lieu de la Q-table",
                "(Embedding 500 → 64).",
                "Replay buffer + target net.",
            ],
        ),
    ]
    ncol = len(cols)
    gap = Inches(0.42)
    colw = (CW - gap * (ncol - 1)) / ncol
    y = Inches(2.85)
    for i, (ctitle, lines_) in enumerate(cols):
        cx = ML + (colw + gap) * i
        rule(s, cx, y, Inches(0.42), CORAL)
        tf = _tf(s, cx, y + Inches(0.16), colw, Inches(2.6))
        line(tf, ctitle, size=18, color=BLUE, bold=True, ls=1.05, first=True)
        for ln in lines_:
            line(tf, ln, size=12.5, color=INK, sb=7, ls=1.18)
        if i < ncol - 1:
            tf = _tf(s, cx + colw + Inches(0.03), y + Inches(0.9), gap, Inches(0.5))
            line(
                tf,
                "→",
                size=20,
                color=GRAY,
                bold=True,
                align=PP_ALIGN.CENTER,
                first=True,
            )
    tf = _tf(s, ML, Inches(5.9), CW, Inches(0.8))
    line(
        tf,
        "Même boucle d'entraînement, mêmes hyperparamètres tabulaires : "
        "toute différence mesurée vient de la règle de mise à jour, pas du "
        "harnais.",
        size=14,
        color=GRAY,
        italic=True,
        ls=1.25,
        first=True,
    )
    footer(s, nxt())
    notes(
        s,
        "ALEXIS. Une phrase par colonne, pas plus. Insister sur la "
        "dernière ligne : c'est ce qui rend la comparaison honnête. "
        "Détail si question : MC à pas constant car la politique "
        "s'améliore pendant l'entraînement.",
    )

    # 4 : mesurer juste (avant / après)
    s = blank(prs)
    eyebrow(s, "Le protocole")
    headline(s, "Avant de comparer des agents, on a corrigé la mesure")
    gap = Inches(0.6)
    colw = (CW - gap) / 2
    y = Inches(2.75)
    card(s, ML, y, colw, Inches(3.0), fill=RGBColor(0xF6, 0xF7, 0xF9))
    tf = _tf(s, ML + Inches(0.3), y + Inches(0.25), colw - Inches(0.6), Inches(2.6))
    line(tf, "✕  Protocole naïf", size=16, color=GRAY, bold=True, first=True)
    for ln in [
        "Succès = reward > 0",
        "Même seed pour le train et le test",
        "Écart-type brut, sans intervalle de confiance",
    ]:
        line(tf, ln, size=14, color=GRAY, sb=10, ls=1.2)
    cx = ML + colw + gap
    card(s, cx, y, colw, Inches(3.0), fill=TINT, border=BLUE)
    tf = _tf(s, cx + Inches(0.3), y + Inches(0.25), colw - Inches(0.6), Inches(2.6))
    line(tf, "✓  Le nôtre", size=16, color=BLUE, bold=True, first=True)
    for ln in [
        "Succès = flag terminated (vérité terrain)",
        "Seed d'évaluation séparé du seed d'entraînement",
        "IC95 (t de Student) + reproductibilité prouvée par tests",
    ]:
        line(tf, ln, size=14, color=INK, sb=10, ls=1.2)
    tf = _tf(s, ML, Inches(6.1), CW, Inches(0.6))
    line(
        tf,
        "Deux runs from scratch avec le même seed produisent des "
        "métriques bit-identiques, pour les 5 agents.",
        size=14,
        color=GRAY,
        italic=True,
        first=True,
    )
    footer(s, nxt())
    notes(
        s,
        "YANIS. La slide la plus importante avant les résultats. "
        "Anecdote : sans le seed d'éval séparé, changer le nombre "
        "d'épisodes d'entraînement changeait les états de test, donc "
        "aucun sweep n'aurait été comparable.",
    )

    # 5 : évaluation exhaustive
    s = blank(prs)
    eyebrow(s, "Le protocole")
    headline(s, "Tester les 300 départs, un par un")
    add_figure(s, "exhaustive_heatmap_dqn.png", y=Inches(2.3), width=Inches(6.4))
    tf = _tf(s, ML, Inches(6.3), CW, Inches(0.7))
    line(
        tf,
        "300 départs agrégés sur les 25 cases du taxi (12 combinaisons "
        "passager/destination par case). Les 2 cases encadrées : les seuls "
        "échecs du DQN, sur certains seeds.",
        size=14,
        color=GRAY,
        italic=True,
        align=PP_ALIGN.CENTER,
        ls=1.25,
        first=True,
    )
    footer(s, nxt())
    notes(
        s,
        "ALEXIS. C'est LA feature différenciante du protocole. "
        "Transition démo : « plutôt que d'en parler, on vous le "
        "montre. »",
    )

    # 6 : demo 1
    s = demo_divider(
        prs,
        1,
        "Le dashboard, du replay à la heatmap",
        [
            "Historique des runs : tout est versionné (seeds, sha git, config)",
            "Run officiel → courbes de convergence (ruban = IC95 sur 5 seeds)",
            "Play live : le Q-Learning livre en ~13 pas sous vos yeux",
            "Heatmap exhaustive : 300/300 pour Q-Learning, 2 cases "
            "encadrées en échec pour le DQN",
        ],
        "captures sur la slide précédente et la suivante",
    )
    nxt()
    notes(
        s,
        "ARMAN pilote, ALEXIS commente. 2 minutes max, chronométrées. "
        "Dashboard déjà ouvert sur la page d'accueil depuis le début.",
    )

    # 7 : résultats officiels
    s = blank(prs)
    eyebrow(s, "Résultats")
    headline(s, "Benchmark officiel : 25 runs, éval exhaustive")
    add_figure(s, "benchmark_table.png", y=Inches(2.2), width=Inches(7.4))
    stat_row(
        s,
        Inches(5.85),
        [
            (
                "± 0,0",
                "IC95 de SARSA et Q-Learning : politique optimale exacte, "
                "5 seeds sur 5",
            ),
            ("99,5 %", "Monte Carlo : il paie la variance de ses cibles"),
            ("×30", "le surcoût du DQN pour un résultat légèrement inférieur"),
        ],
        big=26,
    )
    footer(s, nxt())
    notes(
        s,
        "JEAN. Lire le tableau ligne par ligne en 45 secondes. "
        "Le point à marteler : les tabulaires font EXACTEMENT pareil "
        "sur chaque seed, le DQN non. Ça annonce la partie enquête.",
    )

    # 8 : hyperparamètres par la mesure
    s = blank(prs)
    eyebrow(s, "Hyperparamètres")
    headline(s, "Choisis par sweep, pas par intuition")
    add_figure(s, "sweep_epsdecay_convergence.png", y=Inches(2.25), width=Inches(9.8))
    tf = _tf(s, ML, Inches(5.7), CW, Inches(1.2))
    line(
        tf,
        "alpha : aucun effet (env déterministe). epsilon_decay : domine la "
        "vitesse de convergence, pas la performance finale.",
        size=15,
        color=INK,
        bold=True,
        ls=1.25,
        first=True,
    )
    line(
        tf,
        "Le piège : juger 0,9999 sur sa courbe d'entraînement l'aurait fait "
        "rejeter. Sa politique de test est optimale à 100 %.",
        size=14,
        color=GRAY,
        ls=1.25,
        sb=6,
    )
    footer(s, nxt())
    notes(
        s,
        "MICKAEL. Bien préciser à l'oral : dominant SUR LA VITESSE en "
        "train, les KPIs de test sont identiques (100 % partout). C'est "
        "exactement pourquoi on sépare KPIs de train et de test. Chiffres : "
        "convergence 4 300 ép. (0,999) vs 7 800 (0,9995) vs jamais "
        "(0,9999, ε ≈ 0,37 en fin de budget).",
    )

    # 9 : demo 2 (optionnelle)
    s = demo_divider(
        prs,
        2,
        "La page Sweep du dashboard (optionnelle)",
        [
            "Sweep epsilon_decay : KPIs vs valeur du paramètre, barres IC95",
            "Table des configs : les trois atteignent 100 % au test",
            "Convergences superposées : le decay lent semble ne jamais converger",
        ],
        "la figure de la slide précédente suffit, passer directement à "
        "la slide suivante",
    )
    nxt()
    notes(
        s,
        "ARMAN pilote, MICKAEL commente. 90 secondes MAXIMUM. Démo "
        "sacrifiable : si le chrono dépasse 8 minutes à ce stade, on la "
        "saute (la figure de la slide 8 porte déjà le message) et on "
        "enchaîne sur l'enquête DQN.",
    )

    # 10 : variance DQN, l'enquête
    s = blank(prs)
    eyebrow(s, "L'enquête")
    headline(s, "Pourquoi le DQN varie : 3 hypothèses, 3 réfutations")
    add_figure(
        s, "variance_seeds_qlearning_vs_dqn.png", y=Inches(2.2), width=Inches(8.8)
    )
    rows = [
        (
            "Target net trop espacé ?",
            "20 ép. ≡ 100 ép. (7,69 vs 7,68). Mais 500 ép. détruit tout (−63,8).",
        ),
        ("Synchroniser en steps ?", "Pire partout (3,6 à 6,1) et plus de variance."),
        (
            "Double DQN contre le biais du max ?",
            "Dégrade : 6,55 ± 3,43 contre 7,68 ± 0,98.",
        ),
    ]
    y0 = Inches(5.35)
    for i, (hyp, verdict) in enumerate(rows):
        cy = y0 + Inches(0.52) * i
        tf = _tf(s, ML, cy, Inches(4.6), Inches(0.5))
        line(tf, hyp, size=13.5, color=BLUE, bold=True, first=True, ls=1.05)
        rect(s, Inches(5.7), cy + Inches(0.03), Inches(0.012), Inches(0.36), fill=LINE)
        tf = _tf(s, Inches(5.95), cy, Inches(6.4), Inches(0.5))
        line(tf, verdict, size=13, color=INK, first=True, ls=1.1)
    footer(s, nxt())
    notes(
        s,
        "YANIS. La figure d'abord : 5 seeds Q-Learning indiscernables, "
        "5 seeds DQN dispersés. Puis les 3 réfutations. Verdict slide "
        "suivante. Si question : chaque test = sweep 3 seeds, éval "
        "exhaustive, runs versionnés.",
    )

    # 11 : la décision
    s = blank(prs)
    eyebrow(s, "La décision")
    tf = _tf(s, ML, Inches(2.15), Inches(11.0), Inches(0.9))
    line(tf, "“", size=80, color=CORAL, bold=True, first=True)
    tf = _tf(s, ML, Inches(2.75), Inches(11.4), Inches(2.2))
    line(
        tf,
        "Aucun correctif appliqué : chaque variante candidate, mesurée, "
        "fait pire que la configuration par défaut.",
        size=29,
        color=INK,
        bold=True,
        ls=1.15,
        first=True,
    )
    tf = _tf(s, ML, Inches(5.15), Inches(11.4), Inches(1.3))
    line(
        tf,
        "La variance résiduelle (± 0,5 de reward, 2 états sur 300) est "
        "le prix structurel de l'approximation neuronale : le réseau part "
        "d'une initialisation aléatoire là où la Q-table part de zéro et "
        "met à jour chaque état exactement.",
        size=14.5,
        color=GRAY,
        ls=1.3,
        first=True,
    )
    footer(s, nxt())
    notes(
        s,
        "YANIS. Assumer : ne rien changer EST le résultat, parce que "
        "chaque alternative a été mesurée avant/après. C'est la slide "
        "qui montre la maturité scientifique du groupe.",
    )

    # 12 : swimmer
    s = blank(prs)
    eyebrow(s, "Bonus  ·  contrôle continu")
    headline(s, "Swimmer : quand l'état devient continu")
    add_figure(s, "swimmer_td3_vs_dqn.png", y=Inches(2.3), width=Inches(9.2))
    stat_row(
        s,
        Inches(5.8),
        [
            ("361", "reward test du TD3 : il nage"),
            ("−0,7", "le DQN discrétisé s'effondre (pic 38,5 puis 4,7)"),
            ("ℝ⁸ × ℝ²", "obs et actions continues : la Q-table n'existe plus"),
        ],
        big=26,
    )
    footer(s, nxt())
    notes(
        s,
        "ARMAN. Le miroir de la slide 11 : sur Taxi, Double DQN ne sert "
        "à rien ; sur Swimmer, les mêmes idées (double critique, cibles "
        "lissées) séparent un agent qui nage d'un agent qui coule. "
        "Enchaîner sur la vidéo : DEMO 3, la progression 0 % → 100 % "
        "(swimmer_output/runs/td3_demo/videos/progression.mp4).",
    )

    # 13 : conclusion
    closing(prs)
    nxt()

    # --- Backups (après le merci) ---------------------------------------------
    s = blank(prs)
    rect(s, 0, 0, SW, SH, fill=RGBColor(0xF6, 0xF7, 0xF9))
    tf = _tf(s, ML, Inches(3.3), CW, Inches(1.0))
    line(tf, "BACKUP", size=44, color=FAINT, bold=True, spc=4.0, first=True)
    nxt()

    s = blank(prs)
    eyebrow(s, "Backup  ·  convergence")
    headline(s, "Courbes d'entraînement des 5 agents")
    add_figure(s, "benchmark_convergence.png", y=Inches(2.35), width=Inches(8.6))
    footer(s, nxt())

    s = blank(prs)
    eyebrow(s, "Backup  ·  sweep DQN")
    headline(s, "target_update_freq : la zone plate et la falaise")
    add_figure(
        s, "sweep_target_update_freq_kpis.png", y=Inches(2.35), width=Inches(10.0)
    )
    tf = _tf(s, ML, Inches(5.9), CW, Inches(0.8))
    line(
        tf,
        "Rafraîchir 5× plus souvent ne change rien ; attendre 500 "
        "épisodes détruit l'apprentissage (cibles obsolètes).",
        size=14,
        color=GRAY,
        italic=True,
        first=True,
    )
    footer(s, nxt())

    s = blank(prs)
    eyebrow(s, "Backup  ·  reproductibilité")
    headline(s, "Chaque chiffre de la soutenance est rejouable")
    rows = [
        (
            "Benchmark officiel",
            "uv run taxi-driver benchmark --eval-mode "
            "exhaustive  (run 2026-07-03_official_v2)",
        ),
        (
            "Sweeps",
            "uv run taxi-driver sweep --agent dqn --param "
            "double_dqn=0,1 --eval-mode exhaustive",
        ),
        (
            "Preuve de reproductibilité",
            "tests/test_reproducibility.py : "
            "2 runs même seed = métriques bit-identiques",
        ),
        (
            "Traçabilité",
            "manifest.json par run : seeds, sha git, argv, hyperparamètres effectifs",
        ),
    ]
    y0 = Inches(2.9)
    for i, (label, cmd) in enumerate(rows):
        cy = y0 + Inches(0.78) * i
        tf = _tf(s, ML, cy, Inches(3.6), Inches(0.7))
        line(tf, label, size=15, color=BLUE, bold=True, first=True, ls=1.05)
        tf = _tf(s, Inches(4.8), cy, Inches(7.4), Inches(0.7))
        line(tf, cmd, size=12.5, color=INK, first=True, ls=1.15, font="Menlo")
    footer(s, nxt())

    out = Path(__file__).parent / "soutenance.pptx"
    prs.save(out)
    print(f"[done] {out}  ({n[0]} slides)")


if __name__ == "__main__":
    build()
