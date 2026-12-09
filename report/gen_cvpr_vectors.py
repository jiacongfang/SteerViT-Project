#!/usr/bin/env python3
"""Generate publication-grade CVPR/ECCV vector figures (Optima font, zero code IDs).

Outputs inside /share/project/fjc/courses/vison_and_language/report/cvpr_figures/:
  1. fig3_method_pipeline.{pdf,png}
  2. fig4_vision_benchmarks.{pdf,png}
  3. fig7_editing_pareto.{pdf,png}
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.path import Path as MplPath
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, PathPatch, Rectangle
from PIL import Image

ROOT = Path("/share/project/fjc/courses/vison_and_language")
FONT_DIR = ROOT / "report" / "fonts"
OUT_DIR = ROOT / "report" / "cvpr_figures"
EVAL_V2_DIR = ROOT / "outputs" / "steer_rae_v2" / "eval_v2"

# Real visual thumbnails for Fig. 3
THUMB_UMBRELLA = (
    ROOT
    / "outputs"
    / "steer_rae_eval"
    / "full30k_v1_route1b_coco_cfg4.5"
    / "images"
    / "refcoco_7791"
    / "source.png"
)
THUMB_DRINK_SRC = (
    EVAL_V2_DIR
    / "Ours_v2_2_anchored_norm_cfg4.0"
    / "pie_228"
    / "images"
    / "00075-source.png"
)
THUMB_DRINK_EDIT = (
    EVAL_V2_DIR
    / "Ours_v2_2_anchored_norm_cfg4.0"
    / "pie_228"
    / "images"
    / "00075-edited.png"
)


def setup_optima_style() -> None:
    """Register authentic Optima TTF files and configure vector-safe Matplotlib rcParams."""
    for p in sorted(FONT_DIR.glob("Optima-*.ttf")):
        font_manager.fontManager.addfont(str(p))

    plt.rcParams.update(
        {
            "font.family": "Optima",
            "mathtext.fontset": "stixsans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.75,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "text.color": "#1A1A1A",
            "axes.labelcolor": "#1A1A1A",
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "legend.fontsize": 7.2,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


# ---------------------------------------------------------------------------
# SteerViT pastel palette & drawing primitives
# ---------------------------------------------------------------------------
C_MINT = "#D5F6CF"
C_GREY = "#E4E5E7"
C_GREY_LIGHT = "#F3F4F6"
C_CORAL = "#E78A7A"
C_CORAL_LIGHT = "#F9DCD6"
C_SKY = "#9EC3E6"
C_SKY_LIGHT = "#DCEBFA"
C_AMBER = "#F5DC86"
C_AMBER_LIGHT = "#FDF3CC"
C_INK = "#1A1A1A"
C_MUTED = "#475569"

C_OCEAN = "#2B6CB0"
C_TEAL = "#1D8A7E"
C_TERRA = "#D95F43"
C_SLATE = "#94A3B8"
C_GOLD = "#C88A1E"
C_PLUM = "#7C5CBF"


def draw_rbox(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str,
    ec: str = C_INK,
    lw: float = 0.85,
    rad: float = 0.05,
    zorder: int = 2,
    ls: str = "-",
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={rad}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def draw_arrow(
    ax,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: str = C_INK,
    lw: float = 0.85,
    rad: float = 0.0,
    zorder: int = 5,
    style: str = "-|>",
    ms: float = 6.5,
    ls: str = "-",
) -> FancyArrowPatch:
    arr = FancyArrowPatch(
        p0,
        p1,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=style,
        mutation_scale=ms,
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
        shrinkA=0,
        shrinkB=0,
    )
    ax.add_patch(arr)
    return arr


def draw_chip_row(
    ax,
    x0: float,
    y: float,
    chip_w: float,
    chip_h: float,
    gap: float,
    colors: list[str],
    dots_after: int | None = None,
    zorder: int = 5,
) -> list[tuple[float, float]]:
    """Draw SteerViT-style mini token chips and return their centers."""
    centers = []
    cur_x = x0
    for i, col in enumerate(colors):
        if dots_after is not None and i == dots_after:
            ax.text(
                cur_x + gap * 1.15,
                y + chip_h * 0.42,
                "...",
                ha="center",
                va="center",
                fontsize=7.0,
                fontweight="bold",
                color=C_INK,
                zorder=zorder,
            )
            cur_x += gap * 2.3
        draw_rbox(ax, cur_x, y, chip_w, chip_h, fc=col, ec=C_INK, lw=0.65, rad=0.02, zorder=zorder)
        centers.append((cur_x + chip_w / 2, y + chip_h / 2))
        cur_x += chip_w + gap
    return centers


def draw_snowflake(ax, x: float, y: float, size: float = 0.052, zorder: int = 8) -> None:
    """Draw a crisp 6-branch ice-blue vector snowflake (frozen backbone marker)."""
    col_main = "#1E78D2"
    col_barb = "#2B8AE2"
    r = size
    for k in range(6):
        ang = np.deg2rad(90.0 + k * 60.0)
        dx, dy = np.cos(ang), np.sin(ang)
        ax.plot(
            [x, x + r * dx],
            [y, y + r * dy],
            color=col_main,
            lw=0.95,
            solid_capstyle="round",
            zorder=zorder,
        )
        # Symmetrical crystalline chevron barbs
        bx, by = x + 0.56 * r * dx, y + 0.56 * r * dy
        barb_len = 0.38 * r
        for sign in (-1.0, 1.0):
            bang = ang + sign * np.deg2rad(48.0)
            ax.plot(
                [bx, bx + barb_len * np.cos(bang)],
                [by, by + barb_len * np.sin(bang)],
                color=col_barb,
                lw=0.72,
                solid_capstyle="round",
                zorder=zorder,
            )
    ax.add_patch(
        Circle(
            (x, y),
            0.19 * r,
            facecolor="#93C5FD",
            edgecolor=col_main,
            lw=0.55,
            zorder=zorder + 0.5,
        )
    )


def draw_flame(ax, x: float, y: float, size: float = 0.056, zorder: int = 8) -> None:
    """Draw a crisp two-tone vector flame icon (trainable module marker)."""
    s = size
    # Outer flame silhouette (cubic Bezier curves in unit coords centered at (0, 0))
    outer_verts = np.array(
        [
            [0.00, -0.95],  # bottom center
            [0.68, -0.92],  # ctrl 1 (right base)
            [0.92, -0.25],  # ctrl 2 (right belly)
            [0.62, 0.28],   # right shoulder
            [0.44, 0.58],   # ctrl 1 (upper right)
            [0.34, 0.72],   # ctrl 2 (approaching tip)
            [0.06, 1.05],   # flame tip
            [-0.14, 0.72],  # ctrl 1 (left of tip)
            [-0.10, 0.44],  # ctrl 2 (inner left flicker)
            [-0.36, 0.60],  # secondary left lick
            [-0.78, 0.16],  # ctrl 1 (left belly)
            [-0.74, -0.92], # ctrl 2 (left base)
            [0.00, -0.95],  # close at bottom center
        ]
    ) * s + np.array([x, y])
    outer_codes = [
        MplPath.MOVETO,
        MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
    ]
    ax.add_patch(
        PathPatch(
            MplPath(outer_verts, outer_codes),
            facecolor="#F05A28",
            edgecolor="#8C260B",
            lw=0.62,
            zorder=zorder,
        )
    )

    # Inner golden core teardrop
    inner_verts = np.array(
        [
            [0.02, -0.78],
            [0.42, -0.75],
            [0.46, -0.18],
            [0.08, 0.30],
            [-0.28, -0.12],
            [-0.38, -0.75],
            [0.02, -0.78],
        ]
    ) * s + np.array([x, y])
    inner_codes = [
        MplPath.MOVETO,
        MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
    ]
    ax.add_patch(
        PathPatch(
            MplPath(inner_verts, inner_codes),
            facecolor="#FDE047",
            edgecolor="none",
            zorder=zorder + 0.5,
        )
    )


def draw_status_badge(
    ax,
    x: float,
    y: float,
    trainable: bool,
    size: float = 0.048,
    with_circle: bool = True,
    zorder: int = 10,
) -> None:
    """Crisp vector status badge (flame = trainable, blue snowflake = frozen)."""
    if with_circle:
        ec = "#C2410C" if trainable else "#2563EB"
        ax.add_patch(
            Circle(
                (x, y),
                size * 1.48,
                facecolor="white",
                edgecolor=ec,
                lw=0.72,
                zorder=zorder,
            )
        )
    if trainable:
        draw_flame(ax, x, y - size * 0.03, size=size * 1.02, zorder=zorder + 1)
    else:
        draw_snowflake(ax, x, y, size=size * 0.98, zorder=zorder + 1)


def draw_umbrella_mask_grid(ax, x0: float, y0: float, w: float, h: float, zorder: int = 6) -> None:
    """Draw a crisp 10x10 localization heatmap highlighting the upper-left grey umbrella."""
    n = 10
    grid = np.zeros((n, n), dtype=float)
    for r in range(n):
        for c in range(n):
            # Upper-left grey umbrella canopy in refcoco_7791 source image
            dr = (r - 2.1) / 1.55
            dc = (c - 2.55) / 2.25
            d = dr * dr + dc * dc
            if d <= 1.25 and r <= 3:
                grid[r, c] = np.clip(1.10 - 0.62 * d, 0.22, 1.0)
            elif r == 4 and 1 <= c <= 4:
                grid[r, c] = 0.32 if 2 <= c <= 3 else 0.16

    cell_w = w / n
    cell_h = h / n
    ax.add_patch(Rectangle((x0, y0), w, h, facecolor="#E5E7EB", edgecolor=C_INK, lw=0.8, zorder=zorder))
    for r in range(n):
        for c in range(n):
            val = grid[r, c]
            if val > 0.05:
                rgb_bg = np.array([229, 231, 235]) / 255.0
                rgb_fg = np.array([29, 138, 126]) / 255.0  # crisp teal mask matching output tokens
                col = (1.0 - val) * rgb_bg + val * rgb_fg
                rx = x0 + c * cell_w
                ry = y0 + (n - 1 - r) * cell_h
                ax.add_patch(Rectangle((rx, ry), cell_w, cell_h, facecolor=col, edgecolor="none", zorder=zorder + 0.5))
    for i in range(1, n):
        ax.plot([x0 + i * cell_w, x0 + i * cell_w], [y0, y0 + h], color="#CBD5E1", lw=0.22, zorder=zorder + 1)
        ax.plot([x0, x0 + w], [y0 + i * cell_h, y0 + i * cell_h], color="#CBD5E1", lw=0.22, zorder=zorder + 1)
    ax.add_patch(Rectangle((x0, y0), w, h, facecolor="none", edgecolor=C_INK, lw=0.8, zorder=zorder + 2))


def embed_thumbnail(
    ax,
    img_path: Path,
    cx: float,
    cy: float,
    box_w: float,
    box_h: float,
    border_color: str = C_INK,
    lw: float = 0.9,
    zorder: int = 6,
) -> None:
    """Place a crisp image thumbnail in inch coordinates."""
    img = Image.open(img_path).convert("RGB")
    arr = np.asarray(img)
    extent = [cx - box_w / 2, cx + box_w / 2, cy - box_h / 2, cy + box_h / 2]
    ax.imshow(arr, extent=extent, aspect="auto", interpolation="bicubic", zorder=zorder)
    ax.add_patch(
        Rectangle(
            (extent[0], extent[2]),
            box_w,
            box_h,
            facecolor="none",
            edgecolor=border_color,
            linewidth=lw,
            zorder=zorder + 1,
        )
    )


def draw_wine_gate_grid(ax, x0: float, y0: float, w: float, h: float, zorder: int = 6) -> None:
    """Draw a crisp 16x16 spatial edit gate grid highlighting only the wine glass."""
    n = 16
    grid = np.zeros((n, n), dtype=float)
    for r in range(n):
        for c in range(n):
            if 2 <= r <= 5 and abs(c - (9.8 - 0.25 * (r - 2))) < 0.75:
                grid[r, c] = max(grid[r, c], 0.35)
            if 5 <= r <= 9:
                dy = (r - 7.3) / 2.6
                dx = (c - 8.5) / 1.95
                d = dx * dx + dy * dy
                if d <= 1.15:
                    grid[r, c] = max(grid[r, c], np.clip(1.05 - 0.55 * d, 0.25, 1.0))
            if 10 <= r <= 12 and 7.6 <= c <= 9.4:
                grid[r, c] = max(grid[r, c], 0.78 if 8 <= c <= 9 else 0.35)
            if r == 12 and 7 <= c <= 10:
                grid[r, c] = max(grid[r, c], 0.55)

    cell_w = w / n
    cell_h = h / n
    ax.add_patch(Rectangle((x0, y0), w, h, facecolor="#E5E7EB", edgecolor=C_INK, lw=0.85, zorder=zorder))
    for r in range(n):
        for c in range(n):
            val = grid[r, c]
            if val > 0.05:
                rgb_bg = np.array([229, 231, 235]) / 255.0
                rgb_fg = np.array([224, 92, 72]) / 255.0
                col = (1.0 - val) * rgb_bg + val * rgb_fg
                rx = x0 + c * cell_w
                ry = y0 + (n - 1 - r) * cell_h
                ax.add_patch(Rectangle((rx, ry), cell_w, cell_h, facecolor=col, edgecolor="none", zorder=zorder + 0.5))
    for i in range(1, n):
        ax.plot([x0 + i * cell_w, x0 + i * cell_w], [y0, y0 + h], color="#CBD5E1", lw=0.22, zorder=zorder + 1)
        ax.plot([x0, x0 + w], [y0 + i * cell_h, y0 + i * cell_h], color="#CBD5E1", lw=0.22, zorder=zorder + 1)
    ax.add_patch(Rectangle((x0, y0), w, h, facecolor="none", edgecolor=C_INK, lw=0.85, zorder=zorder + 2))


# ---------------------------------------------------------------------------
# FIGURE 3: Method Pipeline (Two-Panel SteerViT-Style Illustration)
# ---------------------------------------------------------------------------
def build_fig3_method_pipeline() -> None:
    fig_w, fig_h = 7.0, 2.90
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=200)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, fig_w)
    ax.set_ylim(0.0, fig_h)
    ax.axis("off")

    # =========================================================================
    # PANEL (a): Direction I — Decoupled Open-World SteerViT (x: 0.05 -> 3.32)
    # Enlarged publication fonts (+1.2 to +1.5 pt) for effortless 2-col legibility
    # =========================================================================
    pa_x, pa_y, pa_w, pa_h = 0.05, 0.05, 3.27, 2.80
    draw_rbox(ax, pa_x, pa_y, pa_w, pa_h, fc=C_MINT, ec=C_INK, lw=1.1, rad=0.10, zorder=1)
    ax.text(
        pa_x + pa_w / 2,
        2.725,
        "(a) Direction I: Decoupled Open-World SteerViT",
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color=C_INK,
        zorder=5,
    )

    # --- Top-left: Prompt -> Frozen Text -> Adapter MLP -> Text tokens ---
    # All boxes & text strictly centered horizontally at x = 0.705
    lx, lw = 0.135, 1.14
    lcx = lx + lw / 2  # 0.705

    draw_rbox(ax, lx, 2.32, lw, 0.26, fc=C_CORAL, ec=C_INK, lw=0.8, rad=0.06, zorder=4)
    ax.text(lcx, 2.45, "“grey umbrella”", ha="center", va="center", fontsize=8.3, fontweight="bold", zorder=6)
    draw_arrow(ax, (lcx, 2.32), (lcx, 2.215), lw=0.85, ms=5.8)

    draw_rbox(ax, lx, 1.815, lw, 0.395, fc=C_GREY, ec=C_INK, lw=0.8, rad=0.05, zorder=4)
    ax.text(lcx, 2.085, "Frozen Text", ha="center", va="center", fontsize=8.3, fontweight="bold", zorder=6)
    ax.text(lcx, 1.92, "RoBERTa / SigLIP2", ha="center", va="center", fontsize=7.3, color=C_MUTED, zorder=6)
    draw_status_badge(ax, lx + lw - 0.015, 2.20, trainable=False, size=0.048)
    draw_arrow(ax, (lcx, 1.815), (lcx, 1.715), lw=0.85, ms=5.8)

    draw_rbox(ax, lx + 0.04, 1.45, lw - 0.08, 0.26, fc=C_CORAL_LIGHT, ec=C_INK, lw=0.8, rad=0.05, zorder=4)
    ax.text(lcx, 1.58, "Adapter MLP", ha="center", va="center", fontsize=8.1, fontweight="bold", zorder=6)
    draw_status_badge(ax, lx + lw - 0.055, 1.70, trainable=True, size=0.048)
    draw_arrow(ax, (lcx, 1.45), (lcx, 1.35), lw=0.85, ms=5.6)

    draw_chip_row(
        ax,
        x0=0.277,
        y=1.195,
        chip_w=0.145,
        chip_h=0.145,
        gap=0.052,
        colors=[C_CORAL, C_CORAL, C_CORAL, C_CORAL],
        dots_after=2,
        zorder=5,
    )
    ax.text(lcx, 1.06, "Text tokens", ha="center", va="center", fontsize=7.4, color=C_MUTED, zorder=6)

    # --- Bottom-left Legend Card (fills Panel (a) bottom-left cleanly!) ---
    lg_x, lg_y, lg_w, lg_h = lx, 0.125, lw, 0.66
    draw_rbox(ax, lg_x, lg_y, lg_w, lg_h, fc="#F5FCF3", ec="#6B8E78", lw=0.75, rad=0.055, zorder=3)
    ax.text(lg_x + lg_w / 2, lg_y + lg_h - 0.10, "Legend", ha="center", va="center", fontsize=7.8, fontweight="bold", color=C_INK, zorder=6)
    ax.plot([lg_x + 0.08, lg_x + lg_w - 0.08], [lg_y + lg_h - 0.185, lg_y + lg_h - 0.185], color="#B7D6B2", lw=0.65, zorder=4)

    r1_y = lg_y + 0.34
    draw_status_badge(ax, lg_x + 0.145, r1_y, trainable=True, size=0.045, with_circle=True)
    ax.text(lg_x + 0.255, r1_y, "Trainable module", ha="left", va="center", fontsize=7.15, color=C_INK, zorder=6)

    r2_y = lg_y + 0.135
    draw_status_badge(ax, lg_x + 0.145, r2_y, trainable=False, size=0.045, with_circle=True)
    ax.text(lg_x + 0.255, r2_y, "Frozen backbone", ha="left", va="center", fontsize=7.15, color=C_INK, zorder=6)

    # --- Top-right: Input Image -> Patch Embedding -> [CLS] + Patch tokens ---
    embed_thumbnail(ax, THUMB_UMBRELLA, cx=2.27, cy=2.365, box_w=0.58, box_h=0.40, lw=0.85, zorder=5)
    ax.text(2.89, 2.365, "Input\nImage", ha="center", va="center", fontsize=7.6, color=C_MUTED, zorder=6)
    draw_arrow(ax, (2.27, 2.165), (2.27, 2.07), lw=0.85, ms=5.6)

    draw_rbox(ax, 1.38, 1.815, 1.81, 0.25, fc=C_SKY_LIGHT, ec=C_INK, lw=0.8, rad=0.04, zorder=4)
    ax.text(2.285, 1.94, "Patch Embedding", ha="center", va="center", fontsize=8.3, fontweight="bold", zorder=6)
    draw_status_badge(ax, 3.175, 2.055, trainable=False, size=0.048)

    cls_x, cls_y, cls_w, cls_h = 1.48, 1.545, 0.30, 0.175
    cls_cx = cls_x + cls_w / 2  # 1.63
    draw_rbox(ax, cls_x, cls_y, cls_w, cls_h, fc=C_OCEAN, ec=C_INK, lw=0.75, rad=0.035, zorder=5)
    ax.text(cls_cx, cls_y + cls_h / 2, "CLS", ha="center", va="center", fontsize=6.9, fontweight="bold", color="white", zorder=6)
    draw_arrow(ax, (cls_cx, 1.815), (cls_cx, cls_y + cls_h + 0.005), lw=0.8, ms=5.0)

    draw_chip_row(
        ax,
        x0=2.067,
        y=1.555,
        chip_w=0.145,
        chip_h=0.155,
        gap=0.052,
        colors=[C_SKY, C_SKY, C_SKY, C_SKY],
        dots_after=2,
        zorder=5,
    )
    draw_arrow(ax, (2.495, 1.815), (2.495, 1.715), lw=0.8, ms=5.0)

    # --- Core: Frozen DINOv2 ViT-B/14 (enlarged text + crisp internal arrows) ---
    vit_x, vit_y, vit_w, vit_h = 1.35, 0.38, 1.90, 1.07
    draw_rbox(ax, vit_x, vit_y, vit_w, vit_h, fc="#EBF5FD", ec=C_INK, lw=0.95, rad=0.07, zorder=2)
    ax.text(vit_x + vit_w - 0.09, vit_y + 0.72, "×6", ha="center", va="center", fontsize=8.2, fontweight="bold", color=C_OCEAN, zorder=6)
    ax.text(vit_x + vit_w / 2, vit_y + 0.088, "Frozen DINOv2 ViT-B/14", ha="center", va="center", fontsize=7.8, fontweight="bold", color=C_MUTED, zorder=6)

    # Patch-Only Cross-Attn (100% centered text + top-right flame badge)
    ca_x, ca_y, ca_w, ca_h = 1.93, 1.125, 1.13, 0.285
    draw_rbox(ax, ca_x, ca_y, ca_w, ca_h, fc="#F6BFB3", ec=C_INK, lw=0.8, rad=0.045, zorder=4)
    ax.text(ca_x + ca_w / 2, ca_y + 0.20, "Patch-Only", ha="center", va="center", fontsize=7.9, fontweight="bold", zorder=6)
    ax.text(ca_x + ca_w / 2, ca_y + 0.085, "Cross-Attn", ha="center", va="center", fontsize=7.9, fontweight="bold", zorder=6)
    draw_status_badge(ax, ca_x + ca_w - 0.015, ca_y + ca_h - 0.01, trainable=True, size=0.045)

    # Per-Token Gate (0.095 in gap above & below for unmistakable arrows!)
    tg_x, tg_y, tg_w, tg_h = 1.93, 0.85, 1.13, 0.18
    draw_rbox(ax, tg_x, tg_y, tg_w, tg_h, fc=C_AMBER, ec="#8B6914", lw=0.75, rad=0.04, zorder=5)
    ax.text(tg_x + tg_w / 2, tg_y + tg_h / 2, "Per-Token Gate", ha="center", va="center", fontsize=7.5, fontweight="bold", color=C_INK, zorder=6)
    draw_status_badge(ax, tg_x + tg_w, tg_y + tg_h / 2, trainable=True, size=0.042)

    # Frozen Self-Attn (100% centered text + right-edge snowflake badge)
    sa_x, sa_y, sa_w, sa_h = 1.44, 0.56, 1.62, 0.195
    draw_rbox(ax, sa_x, sa_y, sa_w, sa_h, fc=C_GREY, ec=C_INK, lw=0.8, rad=0.04, zorder=4)
    ax.text(sa_x + sa_w / 2, sa_y + sa_h / 2, "Frozen Self-Attn", ha="center", va="center", fontsize=7.9, fontweight="bold", zorder=6)
    draw_status_badge(ax, sa_x + sa_w, sa_y + sa_h / 2, trainable=False, size=0.045)

    # Clean, unmistakable arrows inside ViT
    draw_arrow(ax, (1.165, 1.2675), (ca_x - 0.005, 1.2675), color="#B84A39", lw=0.95, ms=6.0, zorder=6)
    draw_arrow(ax, (2.495, 1.555), (2.495, ca_y + ca_h + 0.004), lw=0.85, ms=5.5, zorder=6)
    draw_arrow(ax, (2.495, ca_y), (2.495, tg_y + tg_h + 0.004), lw=0.85, ms=5.5, zorder=6)
    draw_arrow(ax, (2.495, tg_y), (2.495, sa_y + sa_h + 0.004), lw=0.85, ms=5.5, zorder=6)

    # Explicit CLS BYPASS straight down to Self-Attn
    draw_arrow(ax, (cls_cx, cls_y), (cls_cx, sa_y + sa_h + 0.004), color=C_OCEAN, lw=1.45, ms=6.5, zorder=7)
    draw_rbox(ax, 1.385, 0.855, 0.49, 0.255, fc="white", ec=C_OCEAN, lw=0.75, rad=0.04, zorder=8)
    ax.text(cls_cx, 1.032, "CLS", ha="center", va="center", fontsize=7.0, fontweight="bold", color=C_OCEAN, zorder=9)
    ax.text(cls_cx, 0.928, "bypass", ha="center", va="center", fontsize=7.0, fontweight="bold", color=C_OCEAN, zorder=9)

    # --- Compact Output Tokens Row (CLS + Patch tokens) ---
    draw_arrow(ax, (cls_cx, vit_y), (cls_cx, 0.29), color=C_TEAL, lw=0.85, ms=5.2, zorder=6)
    draw_arrow(ax, (2.495, vit_y), (2.495, 0.29), lw=0.85, ms=5.2, zorder=6)

    draw_rbox(ax, 1.48, 0.125, 0.30, 0.16, fc=C_TEAL, ec=C_INK, lw=0.75, rad=0.03, zorder=5)
    ax.text(cls_cx, 0.205, "CLS", ha="center", va="center", fontsize=6.8, fontweight="bold", color="white", zorder=6)
    draw_chip_row(
        ax,
        x0=2.067,
        y=0.125,
        chip_w=0.145,
        chip_h=0.16,
        gap=0.052,
        colors=["#57B872", "#57B872", "#57B872", "#57B872"],
        dots_after=2,
        zorder=5,
    )

    # =========================================================================
    # PANEL (b): Direction II — Unified Steer-RAE Editor (x: 3.39 -> 6.95)
    # 3-row aligned layout with enlarged fonts, 100% centered box labels,
    # strictly ONE status badge per block, zero arrow crossings.
    # =========================================================================
    pb_x, pb_y, pb_w, pb_h = 3.39, 0.05, 3.56, 2.80
    draw_rbox(ax, pb_x, pb_y, pb_w, pb_h, fc="#F6F8FA", ec=C_INK, lw=1.1, rad=0.10, zorder=1)
    ax.text(
        pb_x + pb_w / 2,
        2.725,
        "(b) Direction II: Unified Steer-RAE Editor",
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color=C_INK,
        zorder=5,
    )

    # Shared vertical centerlines across all 3 rows of Panel (b):
    mid_y = 1.47
    bot_y = 0.785

    # --- Far-Left Visual Column: Source Image -> RAE Encoder -> Latent x_src ---
    src_cx, src_cy = 3.79, 2.185
    ax.text(src_cx, 2.55, "Source Image", ha="center", va="center", fontsize=7.4, fontweight="bold", color=C_INK, zorder=6)
    embed_thumbnail(ax, THUMB_DRINK_SRC, cx=src_cx, cy=src_cy, box_w=0.54, box_h=0.54, lw=0.9, zorder=5)

    # Frozen RAE Encoder (strictly ONE snowflake badge, 100% centered text)
    enc_x, enc_y, enc_w, enc_h = 3.455, mid_y - 0.20, 0.67, 0.40
    draw_arrow(ax, (src_cx, src_cy - 0.27), (src_cx, enc_y + enc_h + 0.005), lw=0.85, ms=5.2, zorder=6)
    draw_rbox(ax, enc_x, enc_y, enc_w, enc_h, fc=C_GREY, ec=C_INK, lw=0.8, rad=0.045, zorder=4)
    ax.text(src_cx, enc_y + 0.268, "RAE", ha="center", va="center", fontsize=7.5, fontweight="bold", zorder=6)
    ax.text(src_cx, enc_y + 0.125, "Encoder", ha="center", va="center", fontsize=7.5, fontweight="bold", zorder=6)
    draw_status_badge(ax, enc_x + enc_w - 0.015, enc_y + enc_h - 0.01, trainable=False, size=0.044)

    # Latent x_src (aligned on bot_y)
    xsrc_x, xsrc_y, xsrc_w, xsrc_h = 3.455, bot_y - 0.145, 0.67, 0.29
    draw_arrow(ax, (src_cx, enc_y), (src_cx, xsrc_y + xsrc_h + 0.005), lw=0.85, ms=5.2, zorder=6)
    draw_rbox(ax, xsrc_x, xsrc_y, xsrc_w, xsrc_h, fc=C_GREY_LIGHT, ec=C_INK, lw=0.75, rad=0.045, zorder=4)
    ax.text(src_cx, bot_y, r"Latent $x_{\mathrm{src}}$", ha="center", va="center", fontsize=7.35, fontweight="bold", zorder=6)

    # --- Upper Branch (Mint): Stage 1 · BG-Anchored Steerer ---
    s1_x, s1_y, s1_w, s1_h = 4.22, 1.81, 1.68, 0.805
    draw_rbox(ax, s1_x, s1_y, s1_w, s1_h, fc=C_MINT, ec=C_INK, lw=0.9, rad=0.07, zorder=2)
    ax.text(s1_x + s1_w / 2, s1_y + s1_h - 0.095, "Stage 1 · BG-Anchored Steerer", ha="center", va="center", fontsize=7.65, fontweight="bold", color=C_INK, zorder=6)

    # Subtle sub-group framing SigLIP2 + Cross-Attn together
    grp_x, grp_y, grp_w, grp_h = 4.275, 1.87, 0.98, 0.545
    draw_rbox(ax, grp_x, grp_y, grp_w, grp_h, fc="#EAFBE7", ec="#6B8E78", lw=0.65, rad=0.045, zorder=3)

    # Upper sub-box: Frozen SigLIP2 (1 snowflake)
    sig_x, sig_w = 4.315, 0.90
    sig_y, sig_h = 2.155, 0.23
    draw_rbox(ax, sig_x, sig_y, sig_w, sig_h, fc=C_GREY, ec=C_INK, lw=0.75, rad=0.04, zorder=4)
    ax.text(sig_x + sig_w / 2, sig_y + sig_h / 2, "SigLIP2", ha="center", va="center", fontsize=7.8, fontweight="bold", color=C_INK, zorder=6)
    draw_status_badge(ax, sig_x + sig_w - 0.005, sig_y + sig_h - 0.005, trainable=False, size=0.042)

    # Lower sub-box: Trainable Cross-Attn (1 flame)
    s1ca_y, s1ca_h = 1.90, 0.225
    draw_rbox(ax, sig_x, s1ca_y, sig_w, s1ca_h, fc="#F6BFB3", ec=C_INK, lw=0.75, rad=0.04, zorder=4)
    ax.text(sig_x + sig_w / 2, s1ca_y + s1ca_h / 2, "+ Cross-Attn", ha="center", va="center", fontsize=7.55, fontweight="bold", color="#7C2214", zorder=6)
    draw_status_badge(ax, sig_x + sig_w - 0.005, s1ca_y + 0.008, trainable=True, size=0.042)

    # 16x16 spatial edit gate grid
    draw_wine_gate_grid(ax, x0=5.41, y0=1.99, w=0.41, h=0.41, zorder=5)
    ax.text(5.615, 1.895, r"Gate $g$", ha="center", va="center", fontsize=7.25, fontweight="bold", color=C_INK, zorder=6)
    draw_arrow(ax, (grp_x + grp_w, 2.155), (5.40, 2.155), lw=0.85, ms=5.0, zorder=6)

    # Direct horizontal arrow: Source Image -> SigLIP2
    draw_arrow(ax, (src_cx + 0.27, sig_y + sig_h / 2), (sig_x - 0.005, sig_y + sig_h / 2), lw=0.85, ms=5.2, zorder=6)

    # --- Center Band (mid_y = 1.47): Prompt -> Shared Qwen2.5-1.5B (1 snowflake) ---
    pr_x, pr_y, pr_w, pr_h = 4.22, mid_y - 0.20, 0.69, 0.40
    draw_rbox(ax, pr_x, pr_y, pr_w, pr_h, fc=C_SKY, ec=C_INK, lw=0.8, rad=0.055, zorder=4)
    ax.text(pr_x + pr_w / 2, mid_y + 0.075, "“Change drink", ha="center", va="center", fontsize=7.0, fontweight="bold", zorder=6)
    ax.text(pr_x + pr_w / 2, mid_y - 0.072, "to wine”", ha="center", va="center", fontsize=7.0, fontweight="bold", zorder=6)

    q_x, q_y, q_w, q_h = 4.98, mid_y - 0.20, 0.92, 0.40
    draw_arrow(ax, (pr_x + pr_w, mid_y), (q_x - 0.005, mid_y), lw=0.85, ms=5.0, zorder=6)
    draw_rbox(ax, q_x, q_y, q_w, q_h, fc=C_GREY, ec=C_INK, lw=0.85, rad=0.055, zorder=4)
    ax.text(q_x + q_w / 2, mid_y + 0.075, "Shared", ha="center", va="center", fontsize=7.55, fontweight="bold", zorder=6)
    ax.text(q_x + q_w / 2, mid_y - 0.072, "Qwen2.5-1.5B", ha="center", va="center", fontsize=7.25, fontweight="bold", zorder=6)
    draw_status_badge(ax, q_x + q_w - 0.015, q_y + q_h - 0.01, trainable=False, size=0.044)

    # --- Lower Branch (Sky Blue): Stage 2 · In-Context DiT ---
    s2_x, s2_y, s2_w, s2_h = 4.22, 0.30, 1.68, 0.82
    draw_rbox(ax, s2_x, s2_y, s2_w, s2_h, fc=C_SKY_LIGHT, ec=C_INK, lw=0.9, rad=0.07, zorder=2)
    ax.text(s2_x + s2_w / 2, s2_y + 0.10, "Stage 2 · In-Context DiT", ha="center", va="center", fontsize=7.65, fontweight="bold", color=C_INK, zorder=6)

    # 512-Token DiT (LoRA): strictly ONE flame badge, 100% centered text
    dit_x, dit_y, dit_w, dit_h = 4.29, 0.52, 1.09, 0.535
    draw_rbox(ax, dit_x, dit_y, dit_w, dit_h, fc=C_SKY, ec=C_INK, lw=0.8, rad=0.05, zorder=4)
    ax.text(dit_x + dit_w / 2, dit_y + 0.41, "512-Token DiT", ha="center", va="center", fontsize=7.9, fontweight="bold", zorder=6)
    ax.text(dit_x + dit_w / 2, dit_y + 0.258, "Aligned-RoPE", ha="center", va="center", fontsize=7.15, color="#1E3A5F", zorder=6)
    ax.text(dit_x + dit_w / 2, dit_y + 0.11, "(LoRA)", ha="center", va="center", fontsize=7.1, fontweight="bold", color="#9B3728", zorder=6)
    draw_status_badge(ax, dit_x + dit_w - 0.015, dit_y + dit_h - 0.01, trainable=True, size=0.045)

    xhat_x, xhat_y, xhat_w, xhat_h = 5.50, bot_y - 0.15, 0.33, 0.30
    draw_rbox(ax, xhat_x, xhat_y, xhat_w, xhat_h, fc="white", ec=C_OCEAN, lw=0.8, rad=0.04, zorder=5)
    ax.text(xhat_x + xhat_w / 2, bot_y, r"$\hat{x}_0$", ha="center", va="center", fontsize=8.3, fontweight="bold", color=C_OCEAN, zorder=6)
    draw_arrow(ax, (dit_x + dit_w, bot_y), (xhat_x - 0.005, bot_y), lw=0.85, ms=5.0, zorder=6)

    # Direct symmetrical vertical arrows from Shared Qwen -> Stage 1 Cross-Attn (up) & Stage 2 DiT (down)
    q_branch_x = 5.065
    draw_arrow(ax, (q_branch_x, q_y + q_h), (q_branch_x, s1ca_y - 0.005), color="#B84A39", lw=0.95, ms=5.5, zorder=6)
    draw_arrow(ax, (q_branch_x, q_y), (q_branch_x, dit_y + dit_h + 0.005), color="#1E3A5F", lw=0.95, ms=5.5, zorder=6)

    # Direct horizontal arrow: Latent x_src -> Stage 2 DiT
    draw_arrow(ax, (xsrc_x + xsrc_w, bot_y), (dit_x - 0.005, bot_y), lw=0.85, ms=5.2, zorder=6)

    # --- Right Convergence: All 3 inputs cleanly enter (+) on mid_y = 1.47 ---
    fuse_cx, fuse_cy = 6.085, mid_y
    ax.add_patch(Circle((fuse_cx, fuse_cy), 0.105, facecolor=C_AMBER, edgecolor=C_INK, lw=1.0, zorder=6))
    ax.text(fuse_cx, fuse_cy - 0.005, "+", ha="center", va="center", fontsize=11.0, fontweight="bold", color=C_INK, zorder=7)

    # Fusion formula badge cleanly above (+) / Decoder
    draw_rbox(ax, 5.96, 2.13, 0.945, 0.30, fc=C_AMBER_LIGHT, ec="#8B6914", lw=0.75, rad=0.045, zorder=5)
    ax.text(6.4325, 2.28, r"$(1{-}g)x_{\mathrm{src}}+g\hat{x}_0$", ha="center", va="center", fontsize=7.0, fontweight="bold", color=C_INK, zorder=6)
    ax.plot([6.16, 6.12], [2.13, fuse_cy + 0.11], color="#8B6914", lw=0.75, ls=":", zorder=4)

    # 1) Gate g -> top of (+)
    draw_arrow(ax, (5.83, 2.18), (fuse_cx - 0.035, fuse_cy + 0.105), color="#B84A39", lw=0.95, ms=5.6, rad=-0.20, zorder=6)
    # 2) x_hat_0 -> lower-left of (+)
    draw_arrow(ax, (xhat_x + xhat_w + 0.005, bot_y), (fuse_cx - 0.088, fuse_cy - 0.065), color="#1E3A5F", lw=0.95, ms=5.6, rad=0.16, zorder=6)
    # 3) Explicit residual skip path: Latent x_src -> bottom gutter -> bottom of (+)
    skip_y = 0.135
    ax.plot([src_cx, src_cx], [xsrc_y, skip_y], color=C_OCEAN, lw=1.35, zorder=5)
    ax.plot([src_cx, fuse_cx], [skip_y, skip_y], color=C_OCEAN, lw=1.35, zorder=5)
    draw_arrow(ax, (fuse_cx, skip_y), (fuse_cx, fuse_cy - 0.11), color=C_OCEAN, lw=1.35, ms=6.2, zorder=6)
    ax.text(5.06, 0.215, r"Residual $x_{\mathrm{src}}$", ha="center", va="center", fontsize=6.9, fontweight="bold", color=C_OCEAN, zorder=7)

    # Frozen RAE Decoder (strictly ONE snowflake badge, 100% centered text)
    dec_x, dec_y, dec_w, dec_h = 6.245, mid_y - 0.20, 0.665, 0.40
    draw_rbox(ax, dec_x, dec_y, dec_w, dec_h, fc=C_GREY, ec=C_INK, lw=0.8, rad=0.045, zorder=4)
    ax.text(dec_x + dec_w / 2, dec_y + 0.268, "RAE", ha="center", va="center", fontsize=7.5, fontweight="bold", zorder=6)
    ax.text(dec_x + dec_w / 2, dec_y + 0.125, "Decoder", ha="center", va="center", fontsize=7.5, fontweight="bold", zorder=6)
    draw_status_badge(ax, dec_x + dec_w - 0.015, dec_y + dec_h - 0.01, trainable=False, size=0.044)
    draw_arrow(ax, (fuse_cx + 0.105, fuse_cy), (dec_x - 0.005, fuse_cy), lw=0.85, ms=5.2, zorder=6)

    # Real Edited Wine Output Thumbnail aligned on bot_y
    out_cx, out_cy = dec_x + dec_w / 2, bot_y
    draw_arrow(ax, (out_cx, dec_y), (out_cx, out_cy + 0.275), lw=0.85, ms=5.2, zorder=6)
    embed_thumbnail(ax, THUMB_DRINK_EDIT, cx=out_cx, cy=out_cy, box_w=0.54, box_h=0.54, border_color=C_TEAL, lw=1.2, zorder=5)
    ax.text(out_cx, 0.405, "Edited Output", ha="center", va="center", fontsize=7.4, fontweight="bold", color=C_TEAL, zorder=6)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "fig3_method_pipeline.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT_DIR / "fig3_method_pipeline.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# ---------------------------------------------------------------------------
# FIGURE 4: Vision Benchmarks (2-Panel Vector Chart)
# ---------------------------------------------------------------------------
def build_fig4_vision_benchmarks() -> None:
    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(7.0, 2.68),
        dpi=200,
        gridspec_kw={"width_ratios": [1.14, 1.0], "wspace": 0.28},
    )

    # ------------------------------------------------------------------
    # Panel (a): Relative Gain over Official SteerViT at 24.00M Views (pp)
    # ------------------------------------------------------------------
    tasks_a = [
        "PartImageNet IoU",
        "gRefCOCO N-acc",
        "RefVal IoU@0.5",
        "CAMO F1max",
        "MOSAIC AP",
        "gRefCOCO gIoU",
        "Waterbirds WGA",
        "DAVIS-2017 J&F",
    ]
    official_a = np.array([19.30, 37.97, 36.00, 33.87, 62.89, 35.24, 74.14, 39.67])
    roberta_24m = np.array([39.75, 57.30, 54.79, 51.16, 77.96, 50.17, 83.80, 47.19])
    siglip2_24m = np.array([39.17, 52.43, 53.76, 49.63, 75.58, 47.97, 80.84, 47.40])

    delta_rob = roberta_24m - official_a
    delta_sig = siglip2_24m - official_a

    y = np.arange(len(tasks_a))
    bar_h = 0.36

    b1 = ax1.barh(y - bar_h / 2, delta_rob, height=bar_h, color=C_OCEAN, edgecolor="none", label="Ours (RoBERTa, 24M)", zorder=3)
    b2 = ax1.barh(y + bar_h / 2, delta_sig, height=bar_h, color=C_TEAL, edgecolor="none", label="Ours (SigLIP2, 24M)", zorder=3)

    ax1.axvline(0.0, color="#475569", lw=0.95, ls="--", zorder=4)
    ax1.grid(axis="x", color="#E2E8F0", lw=0.55, zorder=0)
    ax1.set_axisbelow(True)

    for rect, val in zip(b1, delta_rob):
        ax1.text(
            val + 0.35,
            rect.get_y() + rect.get_height() / 2,
            f"+{val:.1f}",
            va="center",
            ha="left",
            fontsize=6.35,
            fontweight="bold",
            color=C_OCEAN,
        )
    for rect, val in zip(b2, delta_sig):
        ax1.text(
            val + 0.35,
            rect.get_y() + rect.get_height() / 2 + 0.05,
            f"+{val:.1f}",
            va="center",
            ha="left",
            fontsize=6.35,
            color=C_TEAL,
        )

    ax1.set_yticks(y)
    ax1.set_yticklabels(tasks_a, fontsize=7.2)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 25.5)
    ax1.set_xlabel("Gain over Official SteerViT at 24M Views (pp)", fontsize=7.5, fontweight="bold")
    ax1.set_title("(a) 24M-View Gains vs. Official SteerViT", fontsize=8.3, fontweight="bold", pad=18)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Clean non-overlapping horizontal legend above axes
    ax1.legend(
        loc="lower center",
        bbox_to_anchor=(0.48, 1.005),
        ncol=2,
        frameon=False,
        fontsize=6.6,
        handlelength=1.1,
        columnspacing=1.0,
    )
    # Clean corner badge for PACO F1max (+45.9 / +41.6 pp) in completely empty bottom-right space
    ax1.text(
        25.0,
        7.35,
        "PACO F1max: +45.9 / +41.6 pp",
        ha="right",
        va="bottom",
        fontsize=6.3,
        fontweight="bold",
        color="#1E3A5F",
        bbox=dict(boxstyle="round,pad=0.25", facecolor=C_SKY_LIGHT, edgecolor=C_OCEAN, lw=0.65),
    )

    # ------------------------------------------------------------------
    # Panel (b): Controlled Per-Token Gate Ablation (+0.04% Params, 5.12M Views)
    # ------------------------------------------------------------------
    tasks_b = [
        "CAMO\nF1max",
        "PODS\nDesc",
        "MVTec\nROC",
        "MVTec\nF1max",
        "RefVal\nIoU@0.5",
        "Waterbirds\nWGA",
    ]
    no_tg = np.array([39.87, 50.23, 84.60, 31.51, 48.29, 82.55])
    with_tg = np.array([57.81, 55.02, 86.96, 33.59, 49.84, 84.11])
    deltas_b = with_tg - no_tg

    x = np.arange(len(tasks_b))
    bw = 0.35

    ax2.bar(x - bw / 2, no_tg, width=bw, color=C_SLATE, edgecolor="none", label="Without Token Gate", zorder=3)
    ax2.bar(x + bw / 2, with_tg, width=bw, color=C_TEAL, edgecolor="none", label="With Token Gate (+0.04%)", zorder=3)

    ax2.grid(axis="y", color="#E2E8F0", lw=0.55, zorder=0)
    ax2.set_axisbelow(True)

    for i, (v0, v1, d) in enumerate(zip(no_tg, with_tg, deltas_b)):
        top = max(v0, v1)
        ax2.text(
            x[i],
            top + 2.0,
            f"+{d:.1f}",
            ha="center",
            va="bottom",
            fontsize=6.9,
            fontweight="bold",
            color="#0F6B60" if d >= 4.0 else C_TEAL,
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels(tasks_b, fontsize=6.7)
    ax2.set_ylim(0, 102)
    ax2.set_ylabel("Score (%)", fontsize=7.5, fontweight="bold")
    ax2.set_title("(b) Controlled Token Gate Ablation (5.12M Views)", fontsize=8.3, fontweight="bold", pad=18)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    ax2.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, 1.005),
        ncol=2,
        frameon=False,
        fontsize=6.55,
        handlelength=1.1,
        columnspacing=0.9,
    )

    fig.subplots_adjust(left=0.145, right=0.985, top=0.82, bottom=0.18)
    fig.savefig(OUT_DIR / "fig4_vision_benchmarks.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT_DIR / "fig4_vision_benchmarks.png", dpi=200, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


# ---------------------------------------------------------------------------
# FIGURE 7: Editing Pareto Frontier (Programmatically loaded from summary.json)
# ---------------------------------------------------------------------------
def load_eval_metric(run_dir: str, bench: str, key: str) -> float:
    path = EVAL_V2_DIR / run_dir / bench / "summary.json"
    data = json.loads(path.read_text())
    return float(data["mean"][key])


def build_fig7_editing_pareto() -> None:
    baselines = [
        ("B1_unsteered", "Unsteered DiT (CFG 4.0)", "#64748B", "o", True),
        ("B1_unsteered_cfg2.0", "Unsteered DiT (CFG 2.0)", "#64748B", "o", False),
        ("B2_vanilla", "Unanchored Steer + DiT", C_TERRA, "s", True),
        ("B3_mask_only", "Mask-Only Context", C_GOLD, "D", True),
        ("B2_frozen_vanilla_segprob", "Unanchored + Latent Gate", C_PLUM, "^", True),
    ]
    ours_chain = [
        ("Ours_anchored", "Ours (No Gate)", False),
        ("Ours_v2_2_anchored_b1.5_cfg4.0", "Ours (Balanced)", False),
        ("Ours_v2_2_anchored_norm_cfg4.0", "Ours (Normalized)", True),
        ("Ours_v2_2_anchored_t3_cfg4.0", "Ours (Sharp)", False),
        ("Ours_v2_2_frozen_anchored_segprob", "Ours (Strict)", False),
    ]

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(7.0, 2.75),
        dpi=200,
        gridspec_kw={"wspace": 0.25},
    )

    # ------------------------------------------------------------------
    # Panel (a): PIE-Bench (N = 228)
    # ------------------------------------------------------------------
    ax1.grid(True, color="#E2E8F0", lw=0.55, zorder=0)
    ax1.set_axisbelow(True)

    ox_a = [load_eval_metric(r, "pie_228", "bg_recon_psnr") for r, _, _ in ours_chain]
    oy_a = [load_eval_metric(r, "pie_228", "dirclip") for r, _, _ in ours_chain]
    ax1.plot(ox_a, oy_a, color=C_TEAL, lw=1.75, zorder=3)

    for (r, label, is_star), xv, yv in zip(ours_chain, ox_a, oy_a):
        if is_star:
            ax1.scatter(xv, yv, s=95, marker="*", facecolor=C_TEAL, edgecolor=C_INK, lw=0.75, zorder=6)
        else:
            ax1.scatter(xv, yv, s=36, marker="o", facecolor=C_TEAL, edgecolor="white", lw=0.75, zorder=5)

    b_pts_a = {}
    for r, label, col, mk, filled in baselines:
        xv = load_eval_metric(r, "pie_228", "bg_recon_psnr")
        yv = load_eval_metric(r, "pie_228", "dirclip")
        b_pts_a[r] = (xv, yv)
        ax1.scatter(
            xv,
            yv,
            s=36 if mk != "D" else 30,
            marker=mk,
            facecolor=col if filled else "white",
            edgecolor=col if not filled else C_INK,
            lw=1.1 if not filled else 0.55,
            zorder=5,
        )

    # Zero-crossing, collision-free annotations for Panel (a)
    ann_a = {
        "B1_unsteered": ("Unsteered DiT (CFG 4.0)", (20.20, 0.1695), "left", "#475569"),
        "B3_mask_only": ("Mask-Only Context", (20.75, 0.1610), "left", "#9A6700"),
        "B2_vanilla": ("Unanchored\nSteer", (17.30, 0.1345), "center", C_TERRA),
        "B1_unsteered_cfg2.0": ("Unsteered\n(CFG 2.0)", (20.30, 0.1410), "center", "#475569"),
        "B2_frozen_vanilla_segprob": ("Unanchored +\nLatent Gate", (25.55, 0.1510), "left", C_PLUM),
    }
    for r, (txt, xy_txt, ha, col) in ann_a.items():
        xv, yv = b_pts_a[r]
        ax1.annotate(
            txt,
            xy=(xv, yv),
            xytext=xy_txt,
            ha=ha,
            va="center",
            fontsize=6.15,
            color=col,
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.55, shrinkA=1, shrinkB=3),
            zorder=7,
        )

    ours_ann_a = [
        (0, "Ours\n(No Gate)", (16.95, 0.1515), "center", False),
        (1, "Ours (Balanced)", (24.15, 0.1285), "right", False),
        (2, "Ours (Normalized)", (28.65, 0.1295), "center", True),
        (3, "Ours (Sharp)", (28.00, 0.1030), "right", False),
        (4, "Ours (Strict)", (28.15, 0.0915), "right", False),
    ]
    for idx, txt, xy_txt, ha, bold in ours_ann_a:
        xv, yv = ox_a[idx], oy_a[idx]
        ax1.annotate(
            txt,
            xy=(xv, yv),
            xytext=xy_txt,
            ha=ha,
            va="center",
            fontsize=6.35 if bold else 6.15,
            fontweight="bold",
            color="#0F6B60" if bold else C_TEAL,
            arrowprops=dict(arrowstyle="-", color=C_TEAL, lw=0.55, alpha=0.75, shrinkA=1, shrinkB=3.5),
            zorder=7,
        )

    # Clean dashed jump arrow strictly in open bottom-left space (ZERO label collisions!)
    ax1.annotate(
        "",
        xy=(27.15, 0.1155),
        xytext=(18.55, 0.1260),
        arrowprops=dict(
            arrowstyle="-|>",
            connectionstyle="arc3,rad=0.22",
            color=C_OCEAN,
            lw=1.1,
            ls="--",
            mutation_scale=8.5,
        ),
        zorder=4,
    )
    ax1.text(
        22.25,
        0.1015,
        "+9.4 to +11.1 dB\nBG Preservation",
        ha="center",
        va="center",
        fontsize=6.4,
        fontweight="bold",
        color=C_OCEAN,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=C_SKY_LIGHT, edgecolor=C_OCEAN, lw=0.65),
        zorder=6,
    )

    ax1.text(
        31.05,
        0.1735,
        r"Better $\uparrow\rightarrow$",
        ha="right",
        va="top",
        fontsize=6.6,
        fontweight="bold",
        color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#ECFDF5", edgecolor=C_TEAL, lw=0.6),
    )

    ax1.set_xlim(15.9, 31.4)
    ax1.set_ylim(0.084, 0.177)
    ax1.set_xlabel(r"Background PSNR vs. Native Recon (dB) $\uparrow$", fontsize=7.4, fontweight="bold")
    ax1.set_ylabel(r"Directional CLIP Similarity $\uparrow$", fontsize=7.4, fontweight="bold")
    ax1.set_title("(a) PIE-Bench (N = 228): BG Preservation vs. Edit Fidelity", fontsize=8.0, fontweight="bold", pad=7)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # ------------------------------------------------------------------
    # Panel (b): Multi-Instance COCO (N = 32)
    # ------------------------------------------------------------------
    ax2.grid(True, color="#E2E8F0", lw=0.55, zorder=0)
    ax2.set_axisbelow(True)

    ox_b = [load_eval_metric(r, "coco_32", "distractor_source_psnr") for r, _, _ in ours_chain]
    oy_b = [load_eval_metric(r, "coco_32", "target_dirclip") for r, _, _ in ours_chain]
    ax2.plot(ox_b, oy_b, color=C_TEAL, lw=1.75, zorder=3)

    for (r, label, is_star), xv, yv in zip(ours_chain, ox_b, oy_b):
        if is_star:
            ax2.scatter(xv, yv, s=95, marker="*", facecolor=C_TEAL, edgecolor=C_INK, lw=0.75, zorder=6)
        else:
            ax2.scatter(xv, yv, s=36, marker="o", facecolor=C_TEAL, edgecolor="white", lw=0.75, zorder=5)

    b_pts_b = {}
    for r, label, col, mk, filled in baselines:
        xv = load_eval_metric(r, "coco_32", "distractor_source_psnr")
        yv = load_eval_metric(r, "coco_32", "target_dirclip")
        b_pts_b[r] = (xv, yv)
        ax2.scatter(
            xv,
            yv,
            s=36 if mk != "D" else 30,
            marker=mk,
            facecolor=col if filled else "white",
            edgecolor=col if not filled else C_INK,
            lw=1.1 if not filled else 0.55,
            zorder=5,
        )

    # Zero-crossing, collision-free annotations for Panel (b)
    ann_b = {
        "B1_unsteered": ("Unsteered\n(CFG 4.0)", (13.06, 0.0985), "right", "#475569"),
        "B3_mask_only": ("Mask-Only\nContext", (13.48, 0.0875), "center", "#9A6700"),
        "B2_vanilla": ("Unanchored Steer", (14.70, 0.1025), "left", C_TERRA),
        "B1_unsteered_cfg2.0": ("Unsteered (CFG 2.0)", (14.32, 0.0785), "right", "#475569"),
        "B2_frozen_vanilla_segprob": ("Unanchored +\nLatent Gate", (15.65, 0.0762), "right", C_PLUM),
    }
    for r, (txt, xy_txt, ha, col) in ann_b.items():
        xv, yv = b_pts_b[r]
        ax2.annotate(
            txt,
            xy=(xv, yv),
            xytext=xy_txt,
            ha=ha,
            va="center",
            fontsize=6.15,
            color=col,
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.55, shrinkA=1, shrinkB=3),
            zorder=7,
        )

    ours_ann_b = [
        (0, "Ours (No Gate)", (13.68, 0.1102), "left", False),
        (1, "Ours (Balanced)", (15.72, 0.0955), "left", False),
        (2, "Ours (Normalized)", (16.82, 0.0878), "center", True),
        (3, "Ours (Sharp)", (16.30, 0.0718), "right", False),
        (4, "Ours (Strict)", (16.60, 0.0666), "right", False),
    ]
    for idx, txt, xy_txt, ha, bold in ours_ann_b:
        xv, yv = ox_b[idx], oy_b[idx]
        ax2.annotate(
            txt,
            xy=(xv, yv),
            xytext=xy_txt,
            ha=ha,
            va="center",
            fontsize=6.35 if bold else 6.15,
            fontweight="bold",
            color="#0F6B60" if bold else C_TEAL,
            arrowprops=dict(arrowstyle="-", color=C_TEAL, lw=0.55, alpha=0.75, shrinkA=1, shrinkB=3.5),
            zorder=7,
        )

    ax2.text(
        12.40,
        0.0695,
        "+3.2 to +3.8 dB\nDistractor Protection",
        ha="left",
        va="center",
        fontsize=6.4,
        fontweight="bold",
        color=C_OCEAN,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=C_SKY_LIGHT, edgecolor=C_OCEAN, lw=0.65),
        zorder=6,
    )

    ax2.text(
        17.78,
        0.1135,
        r"Better $\uparrow\rightarrow$",
        ha="right",
        va="top",
        fontsize=6.6,
        fontweight="bold",
        color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#ECFDF5", edgecolor=C_TEAL, lw=0.6),
    )

    ax2.set_xlim(12.22, 17.95)
    ax2.set_ylim(0.0630, 0.1155)
    ax2.set_xlabel(r"Same-Class Distractor PSNR (dB) $\uparrow$", fontsize=7.4, fontweight="bold")
    ax2.set_ylabel(r"Target Directional CLIP $\uparrow$", fontsize=7.4, fontweight="bold")
    ax2.set_title("(b) Multi-Instance COCO (N = 32): Distractor Protection", fontsize=8.0, fontweight="bold", pad=7)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.subplots_adjust(left=0.085, right=0.985, top=0.88, bottom=0.18)
    fig.savefig(OUT_DIR / "fig7_editing_pareto.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT_DIR / "fig7_editing_pareto.png", dpi=200, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def main() -> None:
    setup_optima_style()
    build_fig3_method_pipeline()
    build_fig4_vision_benchmarks()
    build_fig7_editing_pareto()
    print("Generated all 3 CVPR vector figure pairs successfully in", OUT_DIR)


if __name__ == "__main__":
    main()
