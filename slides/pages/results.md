---
layout: oral
title: "Stronger rejection, focus and robustness"
part: "Extension 1 · Visual grounding"
stage: Results
clicks: 2
---

# Stronger rejection, focus and robustness

<p class="lead" style="margin-top:10px">Gains in <strong>percentage points</strong> over the released SteerViT at the same 24M-view budget.</p>

<GroundResults />

<!--
1:05
We matched the training budget and kept the same frozen RoBERTa encoder. The new model adds only 0.04 percent more trainable parameters. These images illustrate three skills. First, think back to the missing bottle. On gRefCOCO the model now rejects 57 percent of absent queries correctly, up from 38 percent. We also see gains on object parts in PACO and on camouflaged objects in CAMO.

[Click] Second, on multi-object attention steering across four-scene MOSAIC collages, average precision climbs 15.07 points, from 62.89% to 77.96%.

[Click] Third, when a waterbird appears in a misleading habitat, worst-group accuracy improves by almost ten points. The trade-off is a 0.79-point decline on present-only CORE retrieval, from 96.44 to 95.65 percent. To see what happens to background features directly, we can turn them back into pixels.

Source — Project report, Table 2 & §5.2 (Ours RoBERTa, 24M views vs. Official SteerViT).
-->
