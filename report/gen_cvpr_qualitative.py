#!/usr/bin/env python3
"""Generate 4 publication-grade CVPR/ECCV qualitative figures in authentic Optima font.

Outputs in /share/project/fjc/courses/vison_and_language/report/cvpr_figures/:
  1. fig2_repro_attention.{pdf,png}
  2. fig2_repro_core.{pdf,png}
  3. fig5_rae_diagnosis.{pdf,png}
  4. fig6_editing_qualitative.{pdf,png}
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from textwrap import wrap

ROOT = Path("/share/project/fjc/courses/vison_and_language")
REPORT_DIR = ROOT / "report"
OUT_DIR = REPORT_DIR / "cvpr_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

os.environ.update(
    HF_HUB_OFFLINE="1",
    HF_DATASETS_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    HF_HOME=str(ROOT / "hf_cache"),
    HF_DATASETS_CACHE=str(ROOT / "hf_cache/datasets"),
    TRANSFORMERS_CACHE=str(ROOT / "hf_cache/hub"),
    HF_HUB_CACHE=str(ROOT / "hf_cache/hub"),
)
sys.path.insert(0, str(ROOT / "SteerViT" / "src"))

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
from PIL import Image, ImageFilter

# ---------------------------------------------------------------------------
# Mandatory authentic Optima font setup
# ---------------------------------------------------------------------------
for p in sorted((REPORT_DIR / "fonts").glob("Optima-*.ttf")):
    font_manager.fontManager.addfont(str(p))

plt.rcParams.update({
    "font.family": "Optima",
    "mathtext.fontset": "stixsans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

# Shared SteerViT-inspired refined CVPR palette
INK = "#111827"
DARK_BORDER = "#1F2937"
MUTED = "#4B5563"
BANNER_BG = "#F3F4F6"
STRIP_BG = "#F8FAFC"

PDF_DPI = 300
PNG_DPI = 200


def make_figure(width: float, height: float) -> plt.Figure:
    size = tuple(float(np.nextafter(side, np.inf)) for side in (width, height))
    return plt.figure(figsize=size, facecolor="white")


def save_figure(fig: plt.Figure, stem: str) -> None:
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_path = OUT_DIR / f"{stem}.png"
    fig.savefig(
        pdf_path,
        dpi=PDF_DPI,
        metadata={"CreationDate": None, "ModDate": None},
    )
    fig.savefig(png_path, dpi=PNG_DPI)
    plt.close(fig)
    w, h = fig.get_size_inches()
    print(f"[saved] {pdf_path.name} ({w:.2f}x{h:.2f} in, {pdf_path.stat().st_size:,} B) "
          f"| {png_path.name} ({png_path.stat().st_size:,} B)")


def add_rounded_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    facecolor: str,
    edgecolor: str = "none",
    lw: float = 0.8,
    radius: float = 0.05,
    zorder: float = 2.0,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def add_tile_axes(
    fig: plt.Figure,
    img: Image.Image | np.ndarray,
    x_in: float,
    y_top_in: float,
    side_in: float,
    *,
    edge_color: str = DARK_BORDER,
    edge_lw: float = 0.85,
    interpolation: str = "lanczos",
) -> plt.Axes:
    """Place a strictly square image tile using top-down inch coordinates."""
    fig_w, fig_h = fig.get_size_inches()
    y_bot_in = fig_h - y_top_in - side_in
    ax = fig.add_axes((x_in / fig_w, y_bot_in / fig_h, side_in / fig_w, side_in / fig_h))
    ax.imshow(img, interpolation=interpolation)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(edge_color)
        sp.set_linewidth(edge_lw)
    return ax


# ===========================================================================
# FIGURE 1: fig2_repro_attention.{pdf,png}
# ===========================================================================
def center_crop_square(img: Image.Image, size: int = 336) -> Image.Image:
    w, h = img.size
    m = min(w, h)
    left = (w - m) // 2
    top = (h - m) // 2
    return img.crop((left, top, left + m, top + m)).resize((size, size), Image.Resampling.BICUBIC)


def build_mosaic(paths: list[Path], size: int = 336) -> Image.Image:
    half = size // 2
    canvas = Image.new("RGB", (size, size), (120, 120, 120))
    coords = [(0, 0), (half, 0), (0, half), (half, half)]
    for path, (x, y) in zip(paths, coords, strict=True):
        im = center_crop_square(Image.open(path).convert("RGB"), half)
        canvas.paste(im, (x, y))
    return canvas


def overlay_heatmap(img: Image.Image, hmap: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    arr = np.asarray(img.resize((336, 336), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
    hm = hmap.astype(np.float32)
    hm = hm - hm.min()
    if hm.max() > 1e-8:
        hm = hm / hm.max()
    cmap = mpl.colormaps["jet"](hm)[..., :3]
    blended = (1.0 - alpha) * arr + alpha * cmap
    return np.clip(blended, 0.0, 1.0)


def _render_fig2_repro_attention(row_panels: list[list[tuple]]) -> None:
    # Clean 7.0 x 3.55 in canvas (matches fig2_repro_core 1:1; enlarged fonts for 0.49\textwidth subfigure)
    fig_w, fig_h = 7.0, 3.55
    fig = make_figure(fig_w, fig_h)
    bg = fig.add_axes((0, 0, 1, 1), xlim=(0, fig_w), ylim=(fig_h, 0))
    bg.axis("off")

    side = 1.28
    gap = 0.095
    span = 5 * side + 4 * gap
    left = (fig_w - span) / 2.0

    # SteerViT-style pastel pill column headers (uniform width & height, enlarged bold Optima)
    col_headers = [
        ("Input Image", "#E5E7EB", "#6B7280"),
        ("DINOv2\n(Unsteered)", "#D6E8FA", "#3B82F6"),
        ("Reproduced SteerViT\n(Prompt 1)", "#D5F6CF", "#22C55E"),
        ("Reproduced SteerViT\n(Prompt 2)", "#D5F6CF", "#22C55E"),
        ("Reproduced SteerViT\n(Prompt 3)", "#D5F6CF", "#22C55E"),
    ]
    pill_y, pill_h = 0.045, 0.435
    for c, (label, fc, ec) in enumerate(col_headers):
        x0 = left + c * (side + gap)
        add_rounded_box(bg, x0, pill_y, side, pill_h, facecolor=fc, edgecolor=ec, lw=0.9, radius=0.07)
        bg.text(
            x0 + side / 2.0,
            pill_y + pill_h / 2.0,
            label,
            ha="center",
            va="center",
            fontsize=9.1 if c >= 2 else 10.2,
            fontweight="bold",
            color=INK,
            linespacing=1.15,
            zorder=5,
        )

    row_tile_tops = [0.715, 2.230]
    for r, panels in enumerate(row_panels):
        y_tile = row_tile_tops[r]
        y_sub = y_tile - 0.115
        for c, (arr, sub, scol, weight, style) in enumerate(panels):
            x0 = left + c * (side + gap)
            bg.text(
                x0 + side / 2.0,
                y_sub,
                sub,
                ha="center",
                va="center",
                fontsize=8.9 if c == 0 else 10.1,
                fontweight=weight,
                fontstyle=style,
                color=scol,
                zorder=5,
            )
            add_tile_axes(fig, arr, x0, y_tile, side, edge_color=DARK_BORDER, edge_lw=0.9)

    save_figure(fig, "fig2_repro_attention")


def generate_fig2_repro_attention(cached_tiles_dir: Path | None = None) -> None:
    meta_rows = [
        ("2×2 Multi-Scene Mosaic", ["cat", "bus", "pizza"]),
        ("Outdoor Market Stall", ["grey umbrella", "rainbow umbrella", "man in red"]),
    ]

    row_panels = []
    if cached_tiles_dir is not None:
        paths = sorted(Path(cached_tiles_dir).glob("tile-*.png"))
        if len(paths) != 10:
            raise ValueError(f"Expected 10 cached tiles in {cached_tiles_dir}, got {len(paths)}")
        imgs = [np.asarray(Image.open(p).convert("RGB")) for p in paths]
        for r, (scene_name, prompts) in enumerate(meta_rows):
            base = r * 5
            row_panels.append(
                [
                    (imgs[base + 0], scene_name, INK, "bold", "normal"),
                    (imgs[base + 1], "prompt-agnostic", MUTED, "normal", "normal"),
                    (imgs[base + 2], f"“{prompts[0]}”", "#14532D", "bold", "italic"),
                    (imgs[base + 3], f"“{prompts[1]}”", "#14532D", "bold", "italic"),
                    (imgs[base + 4], f"“{prompts[2]}”", "#14532D", "bold", "italic"),
                ]
            )
    else:
        import torch
        from steervit import SteerViT

        ckpt = ROOT / "outputs/repro_dinov2_base_16gpu_bf16/repro_dinov2_base_16gpu_bf16_None_best.pth"
        device = torch.device("cpu")
        print(f"[fig2_repro_attention] Loading checkpoint on CPU: {ckpt.name}")
        model = SteerViT.from_pretrained(str(ckpt), device=device).eval()
        transform = model.get_transforms()

        coco_man = {
            r["id"]: r
            for r in json.loads((ROOT / "outputs/steer_rae_eval/manifests/route1b_coco_referring.json").read_text())
        }
        mosaic_img = build_mosaic(
            [
                ROOT / coco_man["252"]["image_path"],
                ROOT / coco_man["1472"]["image_path"],
                ROOT / coco_man["124"]["image_path"],
                ROOT / coco_man["536"]["image_path"],
            ],
            size=336,
        )
        market_img = center_crop_square(Image.open(ROOT / coco_man["refcoco_7791"]["image_path"]).convert("RGB"), 336)

        rows = [
            (meta_rows[0][0], mosaic_img, meta_rows[0][1]),
            (meta_rows[1][0], market_img, meta_rows[1][1]),
        ]
        with torch.inference_mode():
            for scene_name, img, prompts in rows:
                inp = transform(img).unsqueeze(0).to(device)
                base_hm = model.get_attention_heatmaps(inp, texts=None).squeeze(0).cpu().numpy()
                steered_hms = [model.get_attention_heatmaps(inp, texts=[p]).squeeze(0).cpu().numpy() for p in prompts]
                row_panels.append(
                    [
                        (np.asarray(img), scene_name, INK, "bold", "normal"),
                        (overlay_heatmap(img, base_hm), "prompt-agnostic", MUTED, "normal", "normal"),
                        (overlay_heatmap(img, steered_hms[0]), f"“{prompts[0]}”", "#14532D", "bold", "italic"),
                        (overlay_heatmap(img, steered_hms[1]), f"“{prompts[1]}”", "#14532D", "bold", "italic"),
                        (overlay_heatmap(img, steered_hms[2]), f"“{prompts[2]}”", "#14532D", "bold", "italic"),
                    ]
                )

    _render_fig2_repro_attention(row_panels)


# ===========================================================================
# FIGURE 2: fig2_repro_core.{pdf,png}
# ===========================================================================
def extract_core_tiles_from_pdf() -> list[Image.Image]:
    """Extract the 27 lossless borderless 129x129 RGB tiles directly from the vector PDF."""
    src_pdf = REPORT_DIR / "figures_final" / "fig_repro_core_retrieval.pdf"
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(
            ["pdfimages", "-png", str(src_pdf), f"{td}/tile"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        paths = sorted(Path(td).glob("tile-*.png"))
        if len(paths) != 27:
            raise ValueError(f"Expected 27 embedded tiles in {src_pdf}, got {len(paths)}")
        return [Image.open(p).convert("RGB").copy() for p in paths]


def generate_fig2_repro_core() -> None:
    tiles = extract_core_tiles_from_pdf()
    rows_meta = [
        ("Blender", "the black blender with a transparent glass cup"),
        ("Fruit bowl", "the fruit bowl with fresh red apples"),
        ("Olive oil", "the green glass bottle of olive oil"),
    ]

    # Exact SteerViT Fig. 5 layout on a crisp 7.0 x 3.55 in canvas
    # (matches fig2_repro_attention 1:1; enlarged fonts for 0.49\textwidth subfigure)
    fig_w, fig_h = 7.0, 3.55
    fig = make_figure(fig_w, fig_h)
    bg = fig.add_axes((0, 0, 1, 1), xlim=(0, fig_w), ylim=(fig_h, 0))
    bg.axis("off")

    # Geometry in inches (strictly square tiles, wider center channel for larger Query labels)
    tile = 0.630
    tile_gap = 0.052
    pad_x = 0.075
    box_w = 4 * tile + 3 * tile_gap + 2 * pad_x  # 2.826 in
    left_box_x = 0.055
    right_box_x = fig_w - 0.055 - box_w          # 4.119 in
    center_x = (fig_w - tile) / 2.0              # 3.185 in (1.238 in center channel!)

    box_top = 0.215
    box_h = 3.045

    # Soft pastel outer containers
    add_rounded_box(bg, left_box_x, box_top, box_w, box_h, facecolor="#EBF4FF", edgecolor="#60A5FA", lw=1.1, radius=0.09, zorder=1)
    add_rounded_box(bg, right_box_x, box_top, box_w, box_h, facecolor="#ECFDF3", edgecolor="#34D399", lw=1.1, radius=0.09, zorder=1)

    # Container header pills straddling the top border cleanly (enlarged bold font)
    pill_w, pill_h = 2.15, 0.34
    add_rounded_box(
        bg,
        left_box_x + (box_w - pill_w) / 2.0,
        box_top - pill_h / 2.0,
        pill_w,
        pill_h,
        facecolor="#D6E8FA",
        edgecolor="#3B82F6",
        lw=0.9,
        radius=0.07,
        zorder=4,
    )
    bg.text(
        left_box_x + box_w / 2.0,
        box_top,
        "Unsteered DINOv2",
        ha="center",
        va="center",
        fontsize=11.5,
        fontweight="bold",
        color=INK,
        zorder=5,
    )

    add_rounded_box(
        bg,
        right_box_x + (box_w - pill_w) / 2.0,
        box_top - pill_h / 2.0,
        pill_w,
        pill_h,
        facecolor="#D5F6CF",
        edgecolor="#22C55E",
        lw=0.9,
        radius=0.07,
        zorder=4,
    )
    bg.text(
        right_box_x + box_w / 2.0,
        box_top,
        "Reproduced SteerViT",
        ha="center",
        va="center",
        fontsize=11.5,
        fontweight="bold",
        color=INK,
        zorder=5,
    )

    # 3 rows of tiles (generous inter-row space for larger query & prompt labels)
    row_tile_tops = [0.640, 1.520, 2.400]
    left_xs = [left_box_x + pad_x + i * (tile + tile_gap) for i in range(4)]
    right_xs = [right_box_x + pad_x + i * (tile + tile_gap) for i in range(4)]

    for r, (nice_name, prompt) in enumerate(rows_meta):
        y_tile = row_tile_tops[r]
        base_idx = r * 9
        q_tile = tiles[base_idx]
        left_tiles = tiles[base_idx + 1 : base_idx + 5]
        right_tiles = tiles[base_idx + 5 : base_idx + 9]

        # Query label centered cleanly between containers
        bg.text(
            fig_w / 2.0,
            y_tile - 0.115,
            f"Query ({nice_name})",
            ha="center",
            va="center",
            fontsize=10.0,
            fontweight="bold",
            color=INK,
            zorder=5,
        )

        # Prompt pill on right side (clean quoted prompt matching left attention figure!)
        prompt_text = f"“{prompt}”"
        bg.text(
            right_box_x + box_w / 2.0,
            y_tile - 0.120,
            prompt_text,
            ha="center",
            va="center",
            fontsize=8.6,
            fontweight="bold",
            fontstyle="italic",
            color="#14532D",
            bbox=dict(
                boxstyle="round,pad=0.14,rounding_size=0.14",
                facecolor="white",
                edgecolor="#34D399",
                linewidth=0.75,
            ),
            zorder=5,
        )

        # Center query tile
        add_tile_axes(fig, q_tile, center_x, y_tile, tile, edge_color=DARK_BORDER, edge_lw=1.5)

        # Left 4 tiles (all 0/4 scene-layout distractors -> red #DC2626 2.0pt border)
        for pos, im in enumerate(left_tiles):
            add_tile_axes(fig, im, left_xs[pos], y_tile, tile, edge_color="#DC2626", edge_lw=2.0)

        # Right 4 tiles (all 4/4 target object matches -> green #15803D 2.0pt border)
        for pos, im in enumerate(right_tiles):
            add_tile_axes(fig, im, right_xs[pos], y_tile, tile, edge_color="#15803D", edge_lw=2.0)

    # Bottom similarity direction arrows inside containers (enlarged crisp labels)
    arrow_y = 3.145
    # Left: Less similar <--- Most similar
    bg.text(left_box_x + pad_x, arrow_y, "Less similar", ha="left", va="center", fontsize=10.0, fontweight="bold", color="#1E293B", zorder=5)
    bg.text(left_box_x + box_w - pad_x, arrow_y, "Most similar", ha="right", va="center", fontsize=10.0, fontweight="bold", color="#1E293B", zorder=5)
    bg.add_patch(
        FancyArrowPatch(
            (left_box_x + box_w - pad_x - 0.96, arrow_y),
            (left_box_x + pad_x + 0.90, arrow_y),
            arrowstyle="-|>",
            mutation_scale=10.0,
            color="#1E293B",
            linewidth=1.15,
            zorder=5,
        )
    )

    # Right: Most similar ---> Less similar
    bg.text(right_box_x + pad_x, arrow_y, "Most similar", ha="left", va="center", fontsize=10.0, fontweight="bold", color="#1E293B", zorder=5)
    bg.text(right_box_x + box_w - pad_x, arrow_y, "Less similar", ha="right", va="center", fontsize=10.0, fontweight="bold", color="#1E293B", zorder=5)
    bg.add_patch(
        FancyArrowPatch(
            (right_box_x + pad_x + 0.96, arrow_y),
            (right_box_x + box_w - pad_x - 0.90, arrow_y),
            arrowstyle="-|>",
            mutation_scale=10.0,
            color="#1E293B",
            linewidth=1.15,
            zorder=5,
        )
    )

    # Crisp bottom legend with color swatches (enlarged & symmetrically centered)
    leg_y = 3.415
    sw = 0.125
    bg.add_patch(Rectangle((0.80, leg_y - sw / 2.0), sw, sw, facecolor="white", edgecolor="#15803D", linewidth=2.0, zorder=5))
    bg.text(0.99, leg_y, "Green border: target object match", ha="left", va="center", fontsize=10.2, fontweight="bold", color="#334155")
    bg.text(3.62, leg_y, "|", ha="center", va="center", fontsize=10.4, color="#9CA3AF")
    bg.add_patch(Rectangle((3.80, leg_y - sw / 2.0), sw, sw, facecolor="white", edgecolor="#DC2626", linewidth=2.0, zorder=5))
    bg.text(3.99, leg_y, "Red border: scene-layout distractor", ha="left", va="center", fontsize=10.2, fontweight="bold", color="#334155")

    save_figure(fig, "fig2_repro_core")


# ===========================================================================
# FIGURE 3: fig5_rae_diagnosis.{pdf,png}
# ===========================================================================
def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def extract_rae_gallery_tiles(
    directory: Path,
    columns: int,
    manifest_path: Path,
    rows: list[dict],
    selected: dict[int, tuple[int, ...]],
) -> tuple[dict[str, list[Image.Image]], dict]:
    """Exact verified crop helper matching route3_native_gallery.png layout."""
    side = 192
    width = side * columns
    path = directory / "route3_native_gallery.png"
    data = read_json(directory / "route3_native.json")
    if data["calibration_manifest_sha256"] != hashlib.sha256(manifest_path.read_bytes()).hexdigest():
        raise ValueError(f"Gallery manifest hash differs for {directory}")
    with Image.open(path) as original:
        gallery = original.convert("RGB")
    tiles: dict[str, list[Image.Image]] = {}
    top = 32
    for index, row in enumerate(rows):
        label = f"{row['id']} | {row['referring_prompt']} | GT green, prediction pink"
        lines = wrap(label, max(18, width // 8 - 2))
        height = side + 12 + len(lines) * 18
        tile_top = top + height - side
        if index in selected:
            matte = (245, 246, 247)
            last_caption = gallery.crop((width - side, tile_top - 1, width, tile_top))
            first_tile = gallery.crop((width - side, tile_top, width, tile_top + 1))
            if last_caption.getextrema() != tuple((v, v) for v in matte) or not np.any(
                np.asarray(first_tile) != matte
            ):
                raise ValueError(f"Caption boundary failed for {path}, row {index}")
            crops = []
            for column in selected[index]:
                left = column * side
                crops.append(gallery.crop((left, tile_top, left + side, top + height)))
            tiles[row["id"]] = crops
        top += height
    if gallery.size != (width, top):
        raise ValueError(f"Expected {width} x {top} for {path}, found {gallery.size}")
    return tiles, data["arms"]


def draw_gt_contour(tile: Image.Image, row: dict) -> Image.Image:
    with Image.open(ROOT / row["image_path"]) as source:
        resized = source.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
        expected = resized.resize(tile.size, Image.Resampling.LANCZOS)
    if tile.tobytes() != expected.tobytes():
        raise ValueError(f"Source pixel mismatch for {row['id']}")
    with Image.open(ROOT / row["target_mask"]) as mask:
        region = mask.convert("L").resize(tile.size, Image.Resampling.NEAREST).point(
            lambda value: 255 if value > 127 else 0
        )
    inner = region.filter(ImageFilter.MinFilter(5))
    outline = Image.fromarray(np.asarray(region) != np.asarray(inner)).convert("L")
    return Image.composite(Image.new("RGB", tile.size, "#22E568"), tile, outline)


def generate_fig5_rae_diagnosis() -> None:
    eval_dir = ROOT / "outputs" / "steer_rae_eval"
    manifest = eval_dir / "manifests" / "route3_calib_200.json"
    diverse = sorted(read_json(manifest), key=lambda row: (row.get("dataset", ""), row.get("target_area", 0)))
    rows = [diverse[idx] for idx in np.linspace(0, len(diverse) - 1, 8, dtype=int)]
    indices = (2, 3)  # refcoco_6880 ("right monitor"), refcoco_6351 ("upper left quadrant of food")
    scenes = [rows[idx] for idx in indices]
    if [row["id"] for row in scenes] != ["refcoco_6880", "refcoco_6351"]:
        raise ValueError(f"Unexpected scene IDs: {[row['id'] for row in scenes]}")

    unanchored_tiles, unanchored_arms = extract_rae_gallery_tiles(
        eval_dir / "full30k_v1_route3_core", 12, manifest, rows, {idx: (0, 1, 2, 3) for idx in indices}
    )
    anchored_tiles, anchored_arms = extract_rae_gallery_tiles(
        eval_dir / "full30k_bg5_route3_core", 7, manifest, rows, {idx: (2, 3) for idx in indices}
    )

    # 7.0 x 3.28 in spacious 2 rows x 6 columns
    fig_w, fig_h = 7.0, 3.28
    fig = make_figure(fig_w, fig_h)
    bg = fig.add_axes((0, 0, 1, 1), xlim=(0, fig_w), ylim=(fig_h, 0))
    bg.axis("off")

    side = 1.055
    gap = 0.070
    span = 6 * side + 5 * gap
    left = (fig_w - span) / 2.0

    headers = [
        ("Source (GT)", "GT contour", "#4B5563"),
        ("Native Recon", r"$D(Z_0)$", "#4B5563"),
        ("Unanchored", r"$D(Z_1)$", "#DC2626"),
        ("Unanchored Drift", r"$d_i$", "#DC2626"),
        ("Anchored (Ours)", r"$D(Z_1)$", "#15803D"),
        ("Anchored Drift", r"$d_i$", "#15803D"),
    ]
    for c, (title, sub, accent) in enumerate(headers):
        x0 = left + c * (side + gap)
        cx = x0 + side / 2.0
        bg.text(cx, 0.125, title, ha="center", va="center", fontsize=7.9, fontweight="bold", color=INK)
        bg.text(cx, 0.265, sub, ha="center", va="center", fontsize=7.1, color=MUTED)
        bg.add_patch(Rectangle((x0, 0.345), side, 0.022, facecolor=accent, edgecolor="none"))

    row_banner_tops = [0.415, 1.725]
    banner_h = 0.172
    for r, row in enumerate(scenes):
        key = row["id"]
        src, recon, unanch_dec, unanch_drift = unanchored_tiles[key]
        anch_dec, anch_drift = anchored_tiles[key]
        src_gt = draw_gt_contour(src, row)

        v = unanchored_arms["vanilla"]["per_image"][key]["1.0"]
        b = anchored_arms["bg5"]["per_image"][key]["1.0"]
        badges = (
            None,
            None,
            f'{v["bg_psnr_vs_recon"]:.1f} dB',
            f'{v["fg_bg_ratio"]:.2f}×',
            f'{b["bg_psnr_vs_recon"]:.1f} dB',
            f'{b["fg_bg_ratio"]:.2f}×',
        )

        b_top = row_banner_tops[r]
        add_rounded_box(bg, left, b_top, span, banner_h, facecolor=BANNER_BG, edgecolor="none", radius=0.035)
        bg.text(
            left + 0.08,
            b_top + banner_h / 2.0,
            f'Prompt: “{row["referring_prompt"]}”',
            ha="left",
            va="center",
            fontsize=7.6,
            fontweight="bold",
            color=INK,
        )

        y_tile = b_top + banner_h + 0.030
        tile_list = (src_gt, recon, unanch_dec, unanch_drift, anch_dec, anch_drift)
        for c, (tile, badge) in enumerate(zip(tile_list, badges, strict=True)):
            x0 = left + c * (side + gap)
            interp = "nearest" if c in (3, 5) else "lanczos"
            ax = add_tile_axes(fig, tile, x0, y_tile, side, edge_color=DARK_BORDER, edge_lw=0.75, interpolation=interp)
            if badge:
                ax.text(
                    0.058,
                    0.064,
                    badge,
                    transform=ax.transAxes,
                    ha="left",
                    va="bottom",
                    fontsize=6.95,
                    fontweight="bold",
                    color="white",
                    bbox=dict(
                        facecolor="#111827",
                        alpha=0.84,
                        edgecolor="none",
                        boxstyle="round,pad=0.22,rounding_size=0.18",
                    ),
                )

    # Bottom footer: concise note on left + sleek horizontal magma colorbar on right
    cb_w_in = 1.68
    cb_h_in = 0.072
    cb_x_in = left + span - cb_w_in
    cb_y_top_in = 3.065
    footer_y_in = cb_y_top_in + cb_h_in / 2.0

    bg.text(
        left,
        footer_y_in,
        "Badges show BG PSNR vs. native recon or FG/BG drift ratio.",
        ha="left",
        va="center",
        fontsize=7.0,
        color=MUTED,
    )
    bg.text(
        cb_x_in - 0.10,
        footer_y_in,
        r"Relative Patch Displacement ($0 \rightarrow 1$)",
        ha="right",
        va="center",
        fontsize=7.1,
        color=INK,
    )
    cax = fig.add_axes((
        cb_x_in / fig_w,
        (fig_h - cb_y_top_in - cb_h_in) / fig_h,
        cb_w_in / fig_w,
        cb_h_in / fig_h,
    ))
    scalar = mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0.0, 1.0), cmap="magma")
    cb = fig.colorbar(scalar, cax=cax, orientation="horizontal", ticks=(0.0, 0.5, 1.0))
    cb.outline.set_edgecolor(DARK_BORDER)
    cb.outline.set_linewidth(0.55)
    cb.ax.tick_params(labelsize=6.5, length=2.0, width=0.55, pad=1.6, colors=MUTED)

    save_figure(fig, "fig5_rae_diagnosis")


# ===========================================================================
# FIGURE 4: fig6_editing_qualitative.{pdf,png}
# ===========================================================================
def lookup_eval_v2_record(arm_dir: Path, dataset: str, sample_id: str) -> tuple[dict, Path]:
    ds_dir = arm_dir / dataset
    for jf in sorted(ds_dir.glob("shard-*.json")):
        data = read_json(jf)
        for row in data.get("rows", []):
            if str(row.get("id")) == sample_id:
                return row, ds_dir
    raise KeyError(f"Sample {sample_id} not found in {ds_dir}")


def load_square_png(path: Path) -> Image.Image:
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        if rgb.size[0] != rgb.size[1]:
            m = min(rgb.size)
            left = (rgb.size[0] - m) // 2
            top = (rgb.size[1] - m) // 2
            rgb = rgb.crop((left, top, left + m, top + m))
        return rgb.copy()


def generate_fig6_editing_qualitative() -> None:
    eval_v2 = ROOT / "outputs" / "steer_rae_v2" / "eval_v2"

    # (display header, arm folder or None for Source, pill fill, pill edge, caption strip fill)
    columns = [
        ("Source", None, "#E5E7EB", "#6B7280", "#F3F4F6"),
        ("Unsteered DiT", "B1_unsteered", "#F3F4F6", "#6B7280", "#F8FAFC"),
        ("Unanchored Steer", "B2_vanilla", "#F6D2CC", "#DC2626", "#FEF2F2"),
        ("Unanchored + Gate", "B2_frozen_vanilla_segprob", "#F9E8B5", "#D97706", "#FFFBEB"),
        ("Ours (Balanced)", "Ours_v2_2_anchored_b1.5_cfg4.0", "#D6E8FA", "#2563EB", "#EFF6FF"),
        ("Ours (Normalized)", "Ours_v2_2_anchored_norm_cfg4.0", "#D5F6CF", "#15803D", "#F0FDF4"),
    ]

    # 4 curated qualitative editing rows (clean CVPR labels, zero code IDs)
    rows_spec = [
        ("pie_228", "124000000009", "PIE-Bench", "Change the drink to wine", "#3B82F6"),
        ("pie_228", "123000000009", "PIE-Bench", "Replace the cup with a candle", "#3B82F6"),
        ("coco_32", "295", "Multi-Instance COCO", "Change the couch the man sits on to bright purple", "#0D9488"),
        ("coco_32", "7591", "Multi-Instance COCO", "Change the front red train to a bright blue locomotive", "#0D9488"),
    ]

    # 7.0 x 5.88 in (spacious 4 rows x 6 columns, aligned margins, crisp row gaps)
    fig_w, fig_h = 7.0, 5.88
    fig = make_figure(fig_w, fig_h)
    bg = fig.add_axes((0, 0, 1, 1), xlim=(0, fig_w), ylim=(fig_h, 0))
    bg.axis("off")

    side = 1.030
    gap = 0.092
    span = 6 * side + 5 * gap
    left = (fig_w - span) / 2.0

    # Top SteerViT pastel pill headers
    pill_y, pill_h = 0.040, 0.255
    for c, (header, _, fc, ec, _) in enumerate(columns):
        x0 = left + c * (side + gap)
        add_rounded_box(bg, x0, pill_y, side, pill_h, facecolor=fc, edgecolor=ec, lw=0.85, radius=0.055)
        bg.text(
            x0 + side / 2.0,
            pill_y + pill_h / 2.0,
            header,
            ha="center",
            va="center",
            fontsize=6.95,
            fontweight="bold",
            color=INK,
            zorder=5,
        )

    banner_h = 0.152
    strip_h = 0.126
    gap_bt = 0.018
    gap_ts = 0.014
    inter_row = 0.056
    row_pitch = banner_h + gap_bt + side + gap_ts + strip_h + inter_row
    first_row_top = 0.345

    for r, (dataset, sid, bench_label, prompt_text, tag_color) in enumerate(rows_spec):
        b_top = first_row_top + r * row_pitch
        # Row header bar with subtle left benchmark accent bar
        add_rounded_box(bg, left, b_top, span, banner_h, facecolor=BANNER_BG, edgecolor="none", radius=0.032)
        bg.add_patch(Rectangle((left, b_top + 0.015), 0.042, banner_h - 0.030, facecolor=tag_color, edgecolor="none", zorder=4))
        bg.text(
            left + 0.095,
            b_top + banner_h / 2.0,
            f"{bench_label}   |   “{prompt_text}”",
            ha="left",
            va="center",
            fontsize=7.35,
            fontweight="bold",
            color=INK,
            zorder=5,
        )

        y_tile = b_top + banner_h + gap_bt
        y_strip = y_tile + side + gap_ts

        # Source tile from B1_unsteered
        src_rec, src_dir = lookup_eval_v2_record(eval_v2 / "B1_unsteered", dataset, sid)
        src_img = load_square_png(src_dir / src_rec["source"])

        for c, (_, arm_name, _, ec, strip_fc) in enumerate(columns):
            x0 = left + c * (side + gap)
            if arm_name is None:
                tile = src_img
                caption = "Input image"
                cap_color = MUTED
                cap_weight = "normal"
                tile_edge = DARK_BORDER
                tile_lw = 0.78
            else:
                rec, ds_dir = lookup_eval_v2_record(eval_v2 / arm_name, dataset, sid)
                tile = load_square_png(ds_dir / rec["edited"])
                m = rec["metrics"]
                if dataset == "pie_228":
                    caption = f'BG {m["bg_recon_psnr"]:.1f} dB · Dir {m["dirclip"]:.2f}'
                else:
                    caption = f'BG {m["bg_source_psnr"]:.1f} | Dist {m["distractor_source_psnr"]:.1f} dB'
                cap_color = INK if c >= 4 else "#374151"
                cap_weight = "bold" if c >= 4 else "normal"
                tile_edge = ec if c >= 4 else DARK_BORDER
                tile_lw = 0.95 if c >= 4 else 0.78

            add_tile_axes(fig, tile, x0, y_tile, side, edge_color=tile_edge, edge_lw=tile_lw)
            add_rounded_box(bg, x0, y_strip, side, strip_h, facecolor=strip_fc, edgecolor="none", radius=0.025, zorder=2)
            bg.text(
                x0 + side / 2.0,
                y_strip + strip_h / 2.0,
                caption,
                ha="center",
                va="center",
                fontsize=5.85 if dataset == "coco_32" else 5.95,
                fontweight=cap_weight,
                color=cap_color,
                zorder=5,
            )

    save_figure(fig, "fig6_editing_qualitative")


def main() -> None:
    targets = set(sys.argv[1:]) if len(sys.argv) > 1 else {"attn", "core", "rae", "edit"}
    if "attn" in targets:
        generate_fig2_repro_attention()
    if "core" in targets:
        generate_fig2_repro_core()
    if "rae" in targets:
        generate_fig5_rae_diagnosis()
    if "edit" in targets:
        generate_fig6_editing_qualitative()
    print(f"Completed qualitative CVPR figures: {sorted(targets)}")


if __name__ == "__main__":
    main()
