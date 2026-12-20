---
layout: oral
title: "Background stability and target presence"
part: "Extension 1 · Visual grounding"
stage: Training
clicks: 2
---

# Background stability and target presence

<p class="lead">Two auxiliary losses complement the spatial <strong>no-match</strong> option.</p>

<div class="objectives" style="grid-template-columns:1fr;gap:0;margin-top:14px">
<div class="after1" style="display:grid;grid-template-columns:424px 1fr;align-items:center;min-height:158px">
  <div style="text-align:left">
    <h2 style="font-size:28px"><strong>Background anchoring</strong></h2>
    <p class="muted" style="margin-top:8px;font-size:22px">Penalize changes in feature direction in proportion to the background fraction <i>w</i><sub>i</sub>.</p>
  </div>
<div>

$$
\mathcal L_{\mathrm{bg}} =
\frac{\sum_i w_i \left[1-\cos(z_i,z_i^{\mathrm{orig}})\right]}
     {\sum_i w_i + 10^{-6}}
$$

</div>
</div>
<div class="after2" style="display:grid;grid-template-columns:424px 1fr;align-items:center;min-height:158px;border-top:1px solid var(--rule)">
  <div style="text-align:left">
    <h2 style="font-size:28px"><strong>Target presence</strong></h2>
    <p class="muted" style="margin-top:8px;font-size:22px">Use the highest patch logit to predict whether the object is present.</p>
  </div>
<div>

$$
\mathcal L_{\mathrm{pres}} =
\operatorname{BCE}\!\left(\sigma\!\left(\max_i \ell_i\right),\,y_{\mathrm{present}}\right)
$$

</div>
</div>
</div>

<!--
0:45
The learned no-match logit enters the spatial localization objective alongside patch binary cross-entropy and Dice losses. Two additional terms regularize the patch tokens directly.

[Click] First, background cosine anchoring compares each steered patch token against its detached frozen DINOv2 feature, weighting cosine distance by the patch’s ground-truth background fraction so partial boundary patches receive proportional regularization.

[Click] Second, area-invariant presence calibration takes the maximum logit over spatial image patches—excluding the no-match logit—and supervises its sigmoid with binary cross-entropy. Even a small bottle or object part spanning one or two patches can register high confidence. We optimize these jointly with last-block [CLS] attention routing and masked-crop InfoNCE.

Source — Project report §4.1, visual background anchor and absent-target calibration.
-->
