<div align="center">

# Advancing Steerable Visual Representations: Decoupled Open-World Grounding and Representation-Autoencoder Image Editing

[Jiacong Fang](https://jiacongfang.github.io/) · [Yubin Ke](https://gfrl.github.io/)

Peking University · *Vision and Language Course Project*

[![Report PDF](https://img.shields.io/badge/Report-PDF-b31b1b)](report/main.pdf)
[![Weights](https://img.shields.io/badge/Weights-GitHub%20Releases-green)](https://github.com/jiacongfang/SteerViT-Project/releases)
[![Base Paper](https://img.shields.io/badge/Base%20Paper-SteerViT-blue)](https://arxiv.org/abs/2604.02327)
[![Scale-RAE](https://img.shields.io/badge/Backbone-Scale--RAE-orange)](https://github.com/ZitengWangNYU/Scale-RAE)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

**Presentation** · [View PDF](slides/SteerViT.pdf) · [Download offline HTML with bilingual speaker notes](slides/SteerViT.html?raw=true) · [Slidev source](slides/)

</div>

This repository accompanies our Peking University *Vision and Language* course project report ([`report/main.pdf`](report/main.pdf)), which studies, reproduces, diagnoses, and extends **Steerable Visual Representations (SteerViT)**. Starting from an independent reproduction of SteerViT on DINOv2 ViT-B/14 (**96.07%** vs. 96.0% reported CORE P@1), we identify unconstrained `[CLS]` and spatial patch feature drift as well as spatial-softmax miscalibration on absent or small targets, and develop two lightweight extensions: (1) **Decoupled Open-World SteerViT** for visual understanding and grounding, and (2) **Unified Steer-RAE** for background-anchored, localized instruction-based image editing inside Scale-RAE's native latent space.

---

## Overview

<p align="center">
  <img src="assets/pipeline.png" alt="Overview of Decoupled Open-World SteerViT and Unified Steer-RAE Editor" width="100%">
</p>

**Overview of our two extensions.** **(a) Decoupled Open-World SteerViT:** text cross-attention is restricted strictly to spatial patch tokens with a zero-initialized per-token gate (+0.04% extra trainable parameters relative to SteerViT's ~21M trainable parameters), while `[CLS]` bypasses cross-attention and aggregates steered patches through frozen self-attention under last-block attention routing, masked-crop contrastive alignment (Virtual-Crop InfoNCE), loss-only background anchoring, and area-invariant absent-target calibration. **(b) Unified Steer-RAE Editor:** a single shared `Qwen2.5-1.5B` backbone drives both a Stage-1 background-anchored SigLIP 2 steerer (LoRA disabled) and a Stage-2 512-token in-context LightningDiT editor (LoRA enabled), fused via parameter-free latent residual gating before frozen RAE pixel decoding.

---

## Quick Start

### 1. Environment Setup

Tested on Linux x86-64 with Python 3.10 and PyTorch 2.7.1 (CUDA 12.6).

```bash
conda create -n steervit python=3.10 -y
conda activate steervit

# Install PyTorch (CUDA 12.6) and project dependencies
pip install -r requirements.txt

# Install the modified SteerViT package in editable mode
pip install --no-deps -e SteerViT
```

For **RAE diagnosis and Unified Steer-RAE image editing**, also clone the upstream [Scale-RAE](https://github.com/ZitengWangNYU/Scale-RAE) repository under `third_party/Scale-RAE`:

```bash
mkdir -p third_party
git clone https://github.com/ZitengWangNYU/Scale-RAE.git third_party/Scale-RAE
```

### 2. Released Checkpoints, Pretrained Backbones & Datasets

#### Released Project Checkpoints ([GitHub Releases `v1.0.0`](https://github.com/jiacongfang/SteerViT-Project/releases/tag/v1.0.0))

All final inference checkpoints reported in our paper (optimizer states stripped, verified against our loaders) are hosted on GitHub Releases:

| Checkpoint File | Paper Section / Table | Description |
|---|---|---|
| [`steervit_repro_dinov2_base_125k.pth`](https://github.com/jiacongfang/SteerViT-Project/releases/download/v1.0.0/steervit_repro_dinov2_base_125k.pth) | Sec. 2.2 · Table 1 | Reproduced SteerViT (DINOv2 ViT-B/14 + RoBERTa, 24M views, 96.07% CORE P@1) |
| [`decoupled_steervit_roberta_24m.pth`](https://github.com/jiacongfang/SteerViT-Project/releases/download/v1.0.0/decoupled_steervit_roberta_24m.pth) | Sec. 5.2 · Table 2 | Ours (RoBERTa, 24M views): Decoupled Open-World SteerViT (+0.04% trainable params) |
| [`decoupled_steervit_siglip2_24m.pth`](https://github.com/jiacongfang/SteerViT-Project/releases/download/v1.0.0/decoupled_steervit_siglip2_24m.pth) | Sec. 5.2 · Table 2 | Ours (SigLIP 2, 24M views): Best pixel MVTec localization & wrong-prompt sensitivity |
| [`decoupled_steervit_posttrained_15k.pth`](https://github.com/jiacongfang/SteerViT-Project/releases/download/v1.0.0/decoupled_steervit_posttrained_15k.pth) | Sec. 5.2 · Table 2 | Ours (Post-Trained, +15k steps): Best CORE P@1 (96.57%) & Open-CORE / gRefCOCO refusal |
| [`steer_rae_diag_siglip2_bg5.pt`](https://github.com/jiacongfang/SteerViT-Project/releases/download/v1.0.0/steer_rae_diag_siglip2_bg5.pt) | Sec. 5.3 · Table 3 | Native Scale-RAE SigLIP 2 SO400M background-anchored steerer ($\lambda_{\text{bg}}=5$, 24.11 dB BG PSNR) |
| [`steer_rae_v2_stage1_qwen_anchored.pt`](https://github.com/jiacongfang/SteerViT-Project/releases/download/v1.0.0/steer_rae_v2_stage1_qwen_anchored.pt) | Sec. 5.3 · Table 4 | Unified Steer-RAE Stage-1 Qwen2.5-1.5B + SigLIP 2 background-anchored steerer |
| [`steer_rae_v2_stage2_anchored_editor.pt`](https://github.com/jiacongfang/SteerViT-Project/releases/download/v1.0.0/steer_rae_v2_stage2_anchored_editor.pt) | Sec. 5.3 · Table 4 | Unified Steer-RAE Stage-2 512-token In-Context DiT + Qwen LoRA editor |

Download checkpoints into `./checkpoints/` and verify integrity with `SHA256SUMS.txt`:

```bash
mkdir -p checkpoints
BASE_URL="https://github.com/jiacongfang/SteerViT-Project/releases/download/v1.0.0"
for f in steervit_repro_dinov2_base_125k.pth decoupled_steervit_roberta_24m.pth \
         decoupled_steervit_siglip2_24m.pth decoupled_steervit_posttrained_15k.pth \
         steer_rae_diag_siglip2_bg5.pt steer_rae_v2_stage1_qwen_anchored.pt \
         steer_rae_v2_stage2_anchored_editor.pt SHA256SUMS.txt; do
    curl -L -o "checkpoints/$f" "$BASE_URL/$f"
done
(cd checkpoints && sha256sum -c SHA256SUMS.txt)
```

#### Pretrained Backbones (Hugging Face / `timm`)

| Model | Role | Source |
|---|---|---|
| DINOv2 ViT-B/14 (`vit_base_patch14_dinov2.lvd142m`) | Frozen visual backbone (Reproduction & Vision) | [`timm`](https://huggingface.co/timm/vit_base_patch14_dinov2.lvd142m) |
| RoBERTa-Large (`roberta-large`) | Frozen text encoder (default) | [`FacebookAI/roberta-large`](https://huggingface.co/FacebookAI/roberta-large) |
| SigLIP 2 SO400M (`google/siglip2-so400m-patch14-224` / `384`) | Frozen visual/text tower (Vision & Scale-RAE) | [`google/siglip2-so400m-patch14-224`](https://huggingface.co/google/siglip2-so400m-patch14-224) |
| Official SteerViT Checkpoint | Baseline reference | [`JonaRuthardt/SteerViT`](https://huggingface.co/JonaRuthardt/SteerViT) |
| Scale-RAE (`Qwen2.5-1.5B` + `LightningDiT-2.4B`) | Unified RAE editing backbone | [`nyu-visionx/Scale-RAE-Qwen1.5B_DiT2.4B`](https://huggingface.co/nyu-visionx/Scale-RAE-Qwen1.5B_DiT2.4B) |
| Scale-RAE Pixel Decoder | Frozen RAE RGB decoder | [`nyu-visionx/Scale-RAE`](https://huggingface.co/nyu-visionx) |

#### Datasets & Evaluation Benchmarks

| Dataset / Benchmark | Usage | Official Source |
|---|---|---|
| SteerViT Referential Segmentation | Training & RefVal (COCO + Visual Genome) | [`JonaRuthardt/SteerViT`](https://huggingface.co/datasets/JonaRuthardt/SteerViT) |
| MS COCO 2014 / 2017 | Training images, MOSAIC, Multi-Instance COCO | [cocodataset.org](https://cocodataset.org/) |
| Visual Genome | Training images | [homes.cs.washington.edu/~ranjay/visualgenome](https://homes.cs.washington.edu/~ranjay/visualgenome/) |
| CORE | Conditional object retrieval (6 scenes, 2,390 queries) | [`JonaRuthardt/CORE`](https://huggingface.co/datasets/JonaRuthardt/CORE) |
| MVTec AD | Zero-shot pixel anomaly localization | [mvtec.com/company/research/datasets/mvtec-ad](https://www.mvtec.com/company/research/datasets/mvtec-ad) |
| Waterbirds | Spurious-correlation robustness (WGA) | [nlp.stanford.edu/data/dro/waterbird_complete95_forest2water2.tar.gz](https://nlp.stanford.edu/data/dro/waterbird_complete95_forest2water2.tar.gz) |
| gRefCOCO | Generalized referring segmentation (absent targets) | [github.com/henghuiding/gRefCOCO](https://github.com/henghuiding/gRefCOCO) |
| DAVIS-2017 | Semi-supervised video object propagation | [davischallenge.org/davis2017](https://davischallenge.org/davis2017/code.html) |
| CAMO | Camouflaged object segmentation | [sites.google.com/view/ltnghia/research/camo](https://sites.google.com/view/ltnghia/research/camo) |
| PACO & PartImageNet | Object-part localization | [github.com/facebookresearch/paco](https://github.com/facebookresearch/paco) · [github.com/TACJu/PartImageNet](https://github.com/TACJu/PartImageNet) |
| SPair-71k & StanfordCars | Geometric correspondence & fine-grained recognition | [cvlab.postech.ac.kr/research/SPair-71k](https://cvlab.postech.ac.kr/research/SPair-71k/) · [StanfordCars](https://huggingface.co/datasets/tanganke/stanford_cars) |
| MagicBrush | Stage-2 paired editing training & test (1,053 turns) | [`osunlp/MagicBrush`](https://huggingface.co/datasets/osunlp/MagicBrush) |
| UltraEdit | Stage-2 paired editing training | [`BleachNick/UltraEdit_500k`](https://huggingface.co/datasets/BleachNick/UltraEdit_500k) |
| PIE-Bench | Localized instruction-based editing benchmark | [github.com/cure-lab/DirectInversion](https://github.com/cure-lab/DirectInversion) |

Update `./configs/data_local.yaml` to point to your local COCO and Visual Genome directories:

```yaml
dataset: "JonaRuthardt/SteerViT"
mscoco: "./data/coco"
visual_genome: "./data/visual_genome"
mapillary: "./data/mapillary/images"
```

---

## Reproduction & Experiments

### 1. SteerViT Baseline Reproduction

Train DINOv2 ViT-B/14 SteerViT at the matched 24M positive-view budget (`configs/repro_dinov2_base_16gpu.yaml`, 125k steps at global batch size 192; adjust `batch_size` / `grad_accum_steps` for your GPU count):

```bash
PYTHONPATH=SteerViT/src torchrun --standalone --nproc_per_node=8 \
    SteerViT/train.py \
    --config configs/repro_dinov2_base_16gpu.yaml \
    --data-config configs/data_local.yaml
```

Evaluate CORE conditional retrieval and held-out referential validation probability mass:

```bash
python scripts/eval_repro_suite.py core repro_125000_best --verify-reference
python scripts/eval_repro_suite.py validation repro_125000_best
```

<p align="center">
  <img src="assets/repro_visuals.jpg" alt="Reproduced SteerViT Attention and CORE Retrieval" width="100%">
</p>

| Evaluation Split | Unsteered DINOv2 | Official SteerViT | Repro (80k) | Repro (125k) |
|---|---:|---:|---:|---:|
| CORE Global P@1 (%) | 43.81 | **96.44** | 95.90 | 96.07 |
| CORE Global P@5 (%) | 35.25 | **95.24** | 94.79 | 94.84 |
| Ref. Val Prob. Mass (%) | — | 65.93 | — | **69.45** |
| Ref. Val Loss ↓ | — | 4.517 | — | **4.396** |

---

### 2. Decoupled Open-World SteerViT (Visual Understanding & Grounding)

Train our decoupled models at the matched 24M-view budget (or run the post-trained and no-token-gate ablation configs):

```bash
# Ours (RoBERTa-Large, 24M views)
PYTHONPATH=SteerViT/src torchrun --standalone --nproc_per_node=4 \
    SteerViT/train.py \
    --config configs/vision_v3_roberta_24m.yaml \
    --data-config configs/data_local.yaml

# Ours (SigLIP 2 text encoder, 24M views)
PYTHONPATH=SteerViT/src torchrun --standalone --nproc_per_node=4 \
    SteerViT/train.py \
    --config configs/vision_v3_siglip2_24m.yaml \
    --data-config configs/data_local.yaml

# Controlled ablation without per-token gate (5.12M views)
PYTHONPATH=SteerViT/src torchrun --standalone --nproc_per_node=4 \
    SteerViT/train.py \
    --config configs/vision_v3_roberta_no_tg_20k.yaml \
    --data-config configs/data_local.yaml
```

Evaluate across the visual understanding and open-world grounding benchmark suite (`eval_vision/`; see [`eval_vision/README.md`](eval_vision/README.md) for manifest formatting):

```bash
PYTHONPATH=SteerViT/src:. python -m eval_vision.run_suite \
    --checkpoint path/to/checkpoint.pth \
    --manifest ./data_benchmarks/manifest.json \
    --output-dir ./outputs/eval_vision
```

| Model | CORE P@1 | Drop (W-Pr.) | MOSAIC AP | WB WGA | RefVal pm / IoU@0.5 | MVTec AUROC / PRO | Open-CORE AUROC | gRef N-acc | gRef gIoU | DAVIS J&F | CAMO F1max | PACO F1max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DINOv2 (Unsteered) | 43.81 | 0.00 | 20.94 | **88.01** | 15.97 / 12.74 | 79.53 / 49.21 | 50.00 | 0.00 | 11.00 | 44.31 | 50.80 | 11.00 |
| Official SteerViT | 96.44 | 46.82 | 62.89 | 74.14 | 65.93 / 36.00 | 88.62 / 81.22 | 91.17 | 37.97 | 35.24 | 39.67 | 33.87 | 10.73 |
| Reproduced SteerViT | 96.07 | 49.29 | 57.95 | 70.56 | 69.45 / 34.80 | 88.10 / 81.64 | 89.82 | 44.19 | 36.83 | 44.54 | 38.83 | 36.02 |
| **Ours (RoBERTa, 24M views)** | 95.65 | 50.00 | **77.96** | 83.80 | **72.05 / 54.79** | 88.88 / 82.46 | 93.79 | 57.30 | 50.17 | 47.19 | **51.16** | 56.66 |
| **Ours (SigLIP 2, 24M views)** | 95.77 | **51.63** | 75.58 | 80.84 | 70.73 / 53.76 | **89.24 / 82.76** | 93.11 | 52.43 | 47.97 | **47.40** | 49.63 | 52.36 |
| **Ours (Post-Trained, +15k)** | **96.57** | 50.08 | 77.53 | 80.53 | 70.45 / 51.18 | 86.06 / 78.57 | **95.60** | **65.00** | **51.95** | 46.86 | 32.76 | **58.83** |

---

### 3. Scale-RAE Frozen-Decoder Diagnosis & Unified Steer-RAE Image Editing

#### Frozen-Decoder Feature Diagnosis (`steer_rae/`)

```bash
# Train background-anchored steerer on Scale-RAE's native SigLIP 2 SO400M/14 encoder
PYTHONPATH=SteerViT/src:. torchrun --standalone --nproc_per_node=4 \
    -m steer_rae.train_so400m \
    --config configs/steer_rae_so400m_exp_bs96_30k.yaml \
    --data-config configs/data_local.yaml \
    --bg-anchor-weight 5.0

# Evaluate frozen-decoder background drift and CORE spatial pooling
PYTHONPATH=SteerViT/src:. python -m steer_rae.eval_route3_and_core --help
```

<p align="center">
  <img src="assets/rae_diagnosis.jpg" alt="Qualitative Frozen-Decoder Diagnosis on Native Scale-RAE" width="100%">
</p>

| SigLIP 2 SO400M Steering Variant | $E_{\text{bg}}$ ↓ | FG/BG Ratio ↑ | BG PSNR (dB) ↑ | BG LPIPS ↓ | CORE Disp-$Z_0$ | CORE Head-$Z_1$ |
|---|---:|---:|---:|---:|---:|---:|
| Unanchored ($\lambda_{\text{bg}}=0$) | 1.445 | 1.05× | 16.01 | 0.265 | 45.69 | 93.39 |
| **Anchored ($\lambda_{\text{bg}}=1$, loss-only)** | 0.066 | 3.50× | 22.64 | 0.080 | 78.49 | 94.69 |
| **Anchored ($\lambda_{\text{bg}}=5$, loss-only)** | **0.014** | **5.70×** | **24.11** | **0.058** | **85.86** | 93.77 |
| **Anchored + Per-Token Gate (+0.021%)** | 0.066 | 4.31× | 22.39 | 0.082 | 81.67 | **94.81** |

#### Unified Single-LLM Steer-RAE Image Editor (`steer_rae_v2/`)

```bash
# Stage 1: Train background-anchored SigLIP 2 steerer using Scale-RAE's frozen Qwen2.5-1.5B
CONFIG=configs/steer_rae_v2_stage1_anchored.yaml bash scripts/launch_steer_v2_stage1.sh

# Pre-encode MagicBrush + UltraEdit source/target latents in native Scale-RAE space
PYTHONPATH=SteerViT/src:. python -m steer_rae_v2.preencode_latents --help

# Stage 2: Fine-tune 512-token In-Context LightningDiT + Qwen LoRA
bash scripts/launch_steer_v2_stage2.sh configs/steer_rae_v2_stage2_anchored.yaml

# Stage 3: Evaluate on PIE-Bench (N=228), Multi-Instance COCO (N=32), and MagicBrush (N=1,053)
PYTHONPATH=SteerViT/src:. python -m steer_rae_v2.eval_v2_benchmarks --help
```

| Unified Steer-RAE Editor Variant | PIE BG PSNR (r) ↑ | PIE BG LPIPS (r) ↓ | PIE Struct Dist ↓ | PIE DirCLIP ↑ | COCO BG PSNR (s) ↑ | COCO Dist PSNR (s) ↑ | COCO Tgt DirCLIP ↑ | MB BG PSNR (t) ↑ | MB L1 ↓ | MB DINO ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Unsteered In-Context DiT | 18.32 | 0.2280 | 0.0614 | **0.1609** | 14.06 | 13.45 | 0.0981 | 11.47 | 0.1404 | 0.8189 |
| Unanchored Steer + DiT | 18.76 | 0.2259 | 0.0561 | 0.1531 | 14.71 | 14.32 | 0.0968 | 11.47 | 0.1388 | 0.8042 |
| Mask-Only Context + DiT | 18.85 | 0.2176 | 0.0580 | 0.1539 | 14.44 | 13.61 | 0.0953 | 11.49 | 0.1369 | 0.8185 |
| Unanchored + Raw Gate | 24.74 | 0.0732 | 0.0355 | 0.1429 | 17.80 | 16.23 | 0.0809 | — | — | — |
| Ours (Anchored, No Gate) | 18.14 | 0.2345 | 0.0626 | 0.1600 | 13.89 | 13.23 | **0.1077** | 11.45 | 0.1431 | 0.8111 |
| **Ours (Anchored + Balanced Gate)** | 24.47 | 0.0792 | 0.0349 | 0.1388 | 17.34 | 15.41 | 0.0902 | **12.20** | **0.1003** | **0.8707** |
| **Ours (Anchored + Normalized Gate)** | 27.75 | 0.0429 | 0.0277 | 0.1176 | 18.44 | 16.70 | 0.0805 | — | — | — |
| **Ours (Anchored + Sharp Gate)** | **29.21** | **0.0337** | **0.0251** | 0.1035 | **18.74** | **16.94** | 0.0767 | — | — | — |

<p align="center">
  <img src="assets/editing_qualitative.jpg" alt="Qualitative Editing Comparisons on PIE-Bench and Multi-Instance COCO" width="100%">
</p>

---

## Verification & Unit Tests

```bash
# Offline CPU unit tests for Unified Steer-RAE (Stage 1 Qwen steerer, Stage 2 LoRA / In-Context DiT, latent gating)
PYTHONPATH=SteerViT/src:. pytest -q tests/steer_rae_v2/

# End-to-end GPU DDP smoke test for Decoupled Open-World SteerViT (requires 1 CUDA GPU & COCO/VG data)
PYTHONPATH=SteerViT/src:. python tests/test_decoupled_steervit.py
```

---

## Course Report (LaTeX)

The complete CVPR-formatted course report source, vector/qualitative figures, and compiled PDF live under [`report/`](report/):

```bash
cd report
make pdf     # builds report/main.pdf (pdflatex + bibtex + 3x pdflatex)
make clean   # removes LaTeX intermediate files
```

---

## Project Structure

```text
.
├── assets/                          # README visual previews (teaser, pipeline, diagnosis, editing)
├── configs/
│   ├── data_local.yaml              # Local dataset paths template
│   ├── repro_dinov2_base_16gpu.yaml # SteerViT baseline reproduction config (24M views)
│   ├── vision_v3_roberta_24m.yaml   # Decoupled Open-World SteerViT (RoBERTa, 24M views)
│   ├── vision_v3_siglip2_24m.yaml   # Decoupled Open-World SteerViT (SigLIP 2, 24M views)
│   ├── vision_v3_roberta_pt30k.yaml # Post-trained decoupled variant (+15k steps)
│   ├── vision_v3_roberta_no_tg_20k.yaml # Token-gate ablation config
│   ├── steer_rae_so400m_exp_bs96_30k.yaml # Native Scale-RAE decoder diagnosis config
│   ├── steer_rae_v2_stage1_*.yaml   # Unified Steer-RAE Stage-1 Qwen steerer configs
│   └── steer_rae_v2_stage2_*.yaml   # Unified Steer-RAE Stage-2 In-Context DiT configs
├── SteerViT/                        # Core SteerViT + Decoupled Open-World SteerViT package
│   ├── pyproject.toml
│   ├── train.py
│   ├── core_eval.py
│   └── src/steervit/                # backbone, crossattention, model, objectives, train_data
├── eval_vision/                     # 14-benchmark visual understanding & grounding eval suite
│   ├── README.md
│   ├── run_suite.py
│   └── tasks/                       # core, open_core, mosaic, mvtec, grefcoco, davis_vos, camo, paco_parts, ...
├── steer_rae/                       # Native Scale-RAE decoder diagnosis & training-free FlowEdit
│   ├── model.py
│   ├── train_so400m.py
│   ├── eval_route3_and_core.py
│   └── eval_route1b_editing.py
├── steer_rae_v2/                    # Unified Single-LLM Steer-RAE Image Editor
│   ├── qwen_steer.py
│   ├── train_stage1_qwen_steer.py
│   ├── lora.py
│   ├── incontext_dit.py
│   ├── dataset_edit.py
│   ├── preencode_latents.py
│   ├── train_stage2_edit.py
│   ├── unified_editor.py
│   └── eval_v2_benchmarks.py
├── scripts/
│   ├── eval_repro_suite.py          # CORE & validation probability mass reproduction evaluator
│   ├── launch_steer_v2_stage1.sh
│   └── launch_steer_v2_stage2.sh
├── tests/
│   ├── test_decoupled_steervit.py   # GPU smoke test for Decoupled Open-World SteerViT
│   └── steer_rae_v2/                # Offline CPU unit tests for Stage 1 & Stage 2 Steer-RAE
├── report/
│   ├── Makefile
│   ├── cvpr.sty
│   ├── main.tex
│   ├── main.pdf                     # Compiled 10-page CVPR-format course report
│   ├── references.bib
│   ├── gen_cvpr_vectors.py
│   ├── gen_cvpr_qualitative.py
│   └── cvpr_figures/                # Final vector & qualitative PDF figures
├── requirements.txt
└── LICENSE
```

---

## License & Acknowledgments

This project code is released under the [MIT License](LICENSE). It builds upon [SteerViT](https://arxiv.org/abs/2604.02327) (Ruthardt et al., 2026), [DINOv2](https://github.com/facebookresearch/dinov2), [SigLIP 2](https://huggingface.co/google/siglip2-so400m-patch14-224), [RAE](https://arxiv.org/abs/2510.11690), and [Scale-RAE](https://github.com/ZitengWangNYU/Scale-RAE). Please also respect the licenses of all third-party pretrained weights and benchmark datasets.

## Citation

```bibtex
@misc{fang2026steervitproject,
  title  = {Advancing Steerable Visual Representations: Decoupled Open-World Grounding and Representation-Autoencoder Image Editing},
  author = {Fang, Jiacong and Ke, Yubin},
  year   = {2026},
  note   = {Peking University, Vision and Language Course Project Report},
  url    = {https://github.com/jiacongfang/SteerViT-Project}
}
```
