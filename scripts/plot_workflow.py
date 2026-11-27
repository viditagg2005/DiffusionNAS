#!/usr/bin/env python3
"""Workflow schematic for the report (docs/figures/workflow.{pdf,png}).

Boxes are sized from the measured extent of their text, and the script fails if any text leaves its box,
any two boxes or texts overlap, or the drawing leaves the canvas.

  python scripts/plot_workflow.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FONT_DIR = Path("/usr/share/texmf/fonts/opentype/public/tex-gyre")
for name in ("texgyreheros-regular.otf", "texgyreheros-bold.otf", "texgyreheros-italic.otf"):
    if (FONT_DIR / name).exists():
        font_manager.fontManager.addfont(str(FONT_DIR / name))
FAMILY = "TeX Gyre Heros" if (FONT_DIR / "texgyreheros-regular.otf").exists() else "DejaVu Sans"
plt.rcParams.update({"font.family": FAMILY, "pdf.fonttype": 42})

W = 6.5            # canvas width, inches (ACL text width is ~6.3 in; scaled to \textwidth)
MARGIN = 0.06
LABEL_STRIP = 0.26  # left strip for the rotated track labels
GAP_MIN = 0.16     # minimum horizontal gap between boxes (arrow space)
PAD = 0.075        # inner padding between text and box edge
TITLE_PT, BODY_PT, TAG_PT = 7.6, 6.6, 6.0

COLORS = {
    "cal": ("#eeeeee", "#6b6b6b"),       # uses the calibration split only
    "held": ("#dff0e0", "#2e7d32"),      # prompts never used for selection
    "sim": ("#fde9d4", "#c26a00"),       # surrogate models / simulation
    "space": ("#e3ecf7", "#2f5d9a"),     # the search space itself
}

TRACK_A = [
    ("space", "Search space", ["unit removal", "int8 weights", "sampler, steps", "cache schedules"], None),
    ("cal", "Sensitivity\nprobe", ["24 units + int8", "→ 15 safe units"], "calibration 48×2"),
    ("cal", "Real search", ["random, NSGA-II", "3 seeds × 150"], "calibration 48×2"),
    ("cal", "Finalist lock", ["pre-registered", "→ 10 finalists"], "calibration 48×2"),
    ("held", "Validation", ["finalists", "+ ablation twins", "+ baselines"], "128 prompts × 2"),
    ("held", "Confirmatory\ntest (C1)", ["non-inferiority", "H1–H5, Holm"], "500 new prompts"),
]
TRACK_B = [
    ("sim", "900 real\nevaluations", ["6 objectives", "from the search"], None),
    ("sim", "Surrogate\nbenchmark", ["NSGA-II/III vs", "LHFiD, 5×7 runs"], None),
    ("sim", "SA-LHFiD", ["50 random, then", "5 × fit, LHFiD,", "evaluate 20"], None),
    ("sim", "Simulation", ["calibrated noise", "2 truths × 31"], None),
    ("cal", "C2: real\nhardware", ["4 arms × 6 seeds", "150 evals each"], "calibration 48×2"),
    ("sim", "Ablations", ["11 variants", "2 truths × 31"], None),
]


def lines_of(title, body, tag):
    """(text, size, weight, style) lines of one box, top to bottom."""
    out = [(t, TITLE_PT, "bold", "normal") for t in title.split("\n")]
    out += [(t, BODY_PT, "normal", "normal") for t in body]
    if tag:
        out.append((tag, TAG_PT, "normal", "italic"))
    return out


def measure(fig, renderer, text, size, weight, style):
    t = fig.text(0, 0, text, fontsize=size, fontweight=weight, fontstyle=style)
    box = t.get_window_extent(renderer)
    t.remove()
    return box.width / fig.dpi, box.height / fig.dpi


def main() -> int:
    fig = plt.figure(figsize=(W, 3.0), dpi=200)
    renderer = fig.canvas.get_renderer()
    boxes = [lines_of(*spec[1:]) for spec in TRACK_A + TRACK_B]
    line_h = {s: measure(fig, renderer, "Hg", s, "bold", "normal")[1] * 1.18 for s in (TITLE_PT, BODY_PT, TAG_PT)}
    text_w = max(measure(fig, renderer, t, s, w, st)[0] for b in boxes for t, s, w, st in b)
    text_h = max(sum(line_h[s] for _, s, _, _ in b) for b in boxes)
    bw, bh = text_w + 2 * PAD, text_h + 2 * PAD
    usable = W - 2 * MARGIN - LABEL_STRIP
    gap = (usable - 6 * bw) / 5
    assert gap >= GAP_MIN, f"boxes too wide: gap {gap:.3f} in < {GAP_MIN}"
    row_gap = 0.34          # vertical space between the two tracks (routing line runs here)
    legend_h = 0.22
    H = MARGIN + legend_h + bh + row_gap + bh + MARGIN
    fig.set_size_inches(W, H)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    x0 = MARGIN + LABEL_STRIP
    y_a = H - MARGIN - bh                  # bottom of track A boxes
    y_b = y_a - row_gap - bh               # bottom of track B boxes
    rects, texts = [], []

    def draw_box(col, y, spec):
        kind, title, body, tag = spec
        face, edge = COLORS[kind]
        x = x0 + col * (bw + gap)
        ax.add_patch(FancyBboxPatch((x, y), bw, bh, boxstyle="round,pad=0,rounding_size=0.05",
                                    facecolor=face, edgecolor=edge, linewidth=0.9))
        rects.append((x, y, x + bw, y + bh))
        content = lines_of(title, body, tag)
        total = sum(line_h[s] for _, s, _, _ in content)
        cy = y + bh / 2 + total / 2
        for text, size, weight, style in content:
            cy -= line_h[size]
            t = ax.text(x + bw / 2, cy + line_h[size] / 2, text, ha="center", va="center", fontsize=size,
                        fontweight=weight, fontstyle=style, color="#1a1a1a" if style == "normal" else "#444444")
            texts.append((t, (x, y, x + bw, y + bh)))
        return x

    for col, spec in enumerate(TRACK_A):
        draw_box(col, y_a, spec)
    for col, spec in enumerate(TRACK_B):
        draw_box(col, y_b, spec)

    arrow = dict(arrowstyle="-|>", mutation_scale=7, linewidth=0.9, color="#333333", shrinkA=0, shrinkB=0)
    for y in (y_a, y_b):
        for col in range(5):
            xa = x0 + col * (bw + gap) + bw
            ax.add_patch(FancyArrowPatch((xa + 0.02, y + bh / 2), (xa + gap - 0.02, y + bh / 2), **arrow))
    # real search (A, col 2) feeds the 900 evaluations (B, col 0): down, left, down inside the row gap
    xs = x0 + 2 * (bw + gap) + bw / 2
    xe = x0 + bw / 2
    ym = y_a - row_gap / 2
    ax.plot([xs, xs, xe], [y_a, ym, ym], color="#333333", linewidth=0.9, solid_capstyle="butt")
    ax.add_patch(FancyArrowPatch((xe, ym), (xe, y_b + bh + 0.01), **arrow))

    # rotated track labels in the left strip
    for y, label in ((y_a, "Compression"), (y_b, "Optimizer")):
        t = ax.text(MARGIN + LABEL_STRIP / 2 - 0.02, y + bh / 2, label, rotation=90, ha="center", va="center",
                    fontsize=TITLE_PT, fontweight="bold", color="#2f5d9a" if label == "Compression" else "#c26a00")
        texts.append((t, None))

    # legend
    items = [("space", "search space"), ("cal", "calibration split only"), ("held", "prompts never used for selection"),
             ("sim", "surrogates / simulation")]
    lx, ly = x0, MARGIN + legend_h / 2
    for kind, label in items:
        face, edge = COLORS[kind]
        ax.add_patch(FancyBboxPatch((lx, ly - 0.05), 0.16, 0.10, boxstyle="round,pad=0,rounding_size=0.02",
                                    facecolor=face, edgecolor=edge, linewidth=0.8))
        t = ax.text(lx + 0.22, ly, label, ha="left", va="center", fontsize=BODY_PT, color="#1a1a1a")
        texts.append((t, None))
        fig.canvas.draw()
        lx = t.get_window_extent(renderer).transformed(ax.transData.inverted()).x1 + 0.22

    # ---- checks: text inside its box, no overlaps, nothing off-canvas ----
    fig.canvas.draw()
    inv = ax.transData.inverted()
    extents = []
    for t, rect in texts:
        e = t.get_window_extent(renderer).transformed(inv)
        extents.append((e.x0, e.y0, e.x1, e.y1))
        assert 0 <= e.x0 and e.x1 <= W and 0 <= e.y0 and e.y1 <= H, f"off canvas: {t.get_text()!r}"
        if rect:
            x_lo, y_lo, x_hi, y_hi = rect
            assert e.x0 >= x_lo + 0.02 and e.x1 <= x_hi - 0.02 and e.y0 >= y_lo + 0.015 and e.y1 <= y_hi - 0.015, \
                f"text leaks out of its box: {t.get_text()!r}"

    def overlap(a, b):
        return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]

    for i in range(len(extents)):
        for j in range(i + 1, len(extents)):
            assert not overlap(extents[i], extents[j]), f"text overlap: {texts[i][0].get_text()!r} / {texts[j][0].get_text()!r}"
    for i in range(len(rects)):
        for j in range(i + 1, len(rects)):
            assert not overlap(rects[i], rects[j]), "box overlap"
    assert lx <= W - MARGIN + 0.22, "legend runs off the canvas"

    out = ROOT / "docs" / "figures"
    fig.savefig(out / "workflow.pdf")
    fig.savefig(out / "workflow.png", dpi=300)
    print(f"box {bw:.2f} x {bh:.2f} in, gap {gap:.2f} in, canvas {W} x {H:.2f} in, font {FAMILY}; checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
