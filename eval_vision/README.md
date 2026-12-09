# SteerViT vision evaluation

From the vision worktree root, use the SteerViT environment and source path.

```bash
export PYTHONPATH="$PWD/SteerViT/src:$PWD"
export HF_HOME="$PWD/hf_cache" HF_HUB_OFFLINE=1
envs/steervit/bin/python -B -m eval_vision.run_suite --tasks all --dry-run \
  --output-dir eval_vision/results/preflight
envs/steervit/bin/python -B -m eval_vision.run_suite \
  --checkpoint checkpoints/steervit_dinov2_base.pth --mode steered \
  --tasks core,mosaic,referring_val,open_core --batch-size 8 \
  --output-dir eval_vision/results/official
```

Each task writes one JSON file. The runner also writes `summary.json` and
`summary.md`. It records optional dataset skips and continues past individual
task errors, returning a nonzero exit status for errors. `--dry-run` imports
the selected tasks, resolves dataset paths and runs the COCO/VG exclusion checks
without loading a checkpoint. The suite reads the local assets described in
[data_benchmarks/manifest.json](../data_benchmarks/manifest.json) or uses the
matching directories under `--data-root` when a manifest entry is absent.

Use `--mode unsteered` for the frozen DINOv2 trunk with no text. Heatmap
tasks in this mode still use the checkpoint’s readout head where applicable.
Use `--mode gate_scaled --gate-factor 0.6` to scale trained gate parameters,
or `--mode cfg --cfg-alpha 0.3` to subtract the scaled prompt-free
prediction from the conditioned features, segmentation logits, or attention
heatmap. Global features are L2-normalized after the subtraction.
`--checkpoint` accepts an official or reproduction checkpoint. The in-tree
V2 model is detected through its null logit and calibration methods. An external
loader with the same model interface can be specified using `--model-class
module:Class`. V1 presence scores default to max logit. The optional
`--presence-fallback neg_entropy` uses negative spatial-softmax entropy.

## Protocol details

- **CORE** uses the upstream image transform, FP32 normalization, same-source
  exclusions and independent `topk` calls. The wrong-prompt condition uses one
  seeded alternative class per scene and object. The paper does not publish
  the random draws used in Table 5. The released local snapshot has 2,390
  test rows. A capped run keeps complete source-image groups when possible.
- **MOSAIC** pads each VOC validation image to square and constructs 363 2×2
  mosaics from the seed-42 permutation. The last mosaic reuses three tiles from
  the beginning of that permutation. Pixel masks use the union of all
  instances of each queried class. Patch evaluation ignores fully void patches
  and reports average precision as PR-AUC.
- **FG-CLS** caches frozen global features and fits a deterministic AdamW
  linear probe for 300 epochs by default. Waterbirds reports empirical test
  accuracy, all four group accuracies, WGA, and train-group-weighted accuracy.
  The local ImageWoof fallback uses the 10 synsets on ImageNet's own splits.
- **Dense kNN** constructs a class-conditioned labeled reference bank from the
  dataset training split and scores validation patches by temperature-weighted
  cosine top-k. The default stratified profile uses up to 24 training and
  24 validation images per class and a 4,096-patch bank. The full profile uses
  all train and validation images, with the patch bank size controlled by
  `--knn-bank-patches`. Both foreground and background contribute to binary mIoU.
- **MVTec AD** averages ten anomaly prompt spatial softmax maps. The paper
  gives an example template. The suite records its full template list with
  each result. Each category has independent pixel and image scores, with
  macro averages in the task summary. PRO integrates the complete tied-score
  curve up to FPR 0.3 and uses equal weights per 8-connected region. The
  default pixel metric grid is 256×256 and can be changed with
  `--mvtec-pixel-size`.
- **Referring validation** uses the upstream validation transform and patch
  occupancy rule. IoU is reported both at the per-example oracle threshold
  and at a fixed sigmoid threshold of 0.5. ROC_P pools patch predictions.
- **PODS** uses three distinct reference images per instance and one-vs-all
  cosine ranking within each superclass. PR-AUC uses average precision.
  The local package contains instance names. The default descriptive prompt
  expands those names, and `--pods-descriptions` accepts a JSON map from
  instance label to full prompt for a stronger or paper-matched prompt set.
- **Open-CORE** validates local row IDs and computes AUROC and the FPR at the
  first observed threshold with at least 95% TPR. Open-CORE's evaluation
  units are constructed present/absent prompt pairs on SUN397 variants.
- **gRefCOCO** checks all three evaluation splits and reports refusal for
  all sentences and segmentation for multi-target sentences. It also reports
  generalized IoU across all target counts, where a correctly rejected
  no-target sample receives IoU 1. The fixed operating point uses V2 presence
  0.5 or legacy max logit 0 and a patch sigmoid threshold of 0.5. Negative
  entropy uses half the uniform distribution's negative entropy.
- **SPair-71k** uses large-test pairs and the target bounding-box diameter
  for PCK@0.10. Prompted runs include a prompt-free comparison.
  `--spair-part-prompts` accepts a JSON map of category to keypoint ID to
  part name.
- **DAVIS-2017** propagates only the first-frame mask and prior predictions
  using cosine kNN. The permanent first-frame memory is global. Recent
  temporal memory has a spatial radius. Prompted runs include a prompt-free
  comparison, with per-sequence prompts overridable through a JSON map.
- **CAMO** uses the generic camouflaged object prompt when category metadata
  is unavailable. **PartImageNet** scores native ImageNet test images.
  **PACO** scores COCO val images after filtering training overlap.
  Both part datasets union same-part instances within an image.
  PartImageNet reports macro averages across annotated part categories.
- **GeneCIS Focus Object** checks every reference, target and gallery member
  before ranking. The suite uses the available COCO validation queries and
  reports recall at 1, 2 and 3.

The COCO/VG image IDs are checked in separate namespaces using the crosswalk
expanded exclusions from `train_image_ids.json`. For other datasets, the
suite relies on source provenance, matching the manifest. Dense tasks use
full-frame square resize at the model input. Where `pycocotools` is installed,
the suite uses its COCO rasterizer. The built-in fallback decodes COCO RLE and
rasterizes polygons at pixel centers. Reported metric proportions use 0–1.

`--max-samples` caps the units of each task for smoke testing. This means
mosaics for MOSAIC, paired images for Open-CORE, sampled train and test records
per probe, reduced class and image budgets for dense kNN, and scored frames
for DAVIS. A bounded run can leave an individual statistic undefined when a
stratum lacks either class. Such values are written as JSON `null`.

[Paper and protocol appendix](https://arxiv.org/abs/2604.02327v2)
