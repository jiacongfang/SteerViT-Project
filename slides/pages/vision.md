---
layout: oral
title: "Reproducing SteerViT"
clicks: 1
---

<div class="hero chapter">
  <div class="hero-type">
    <p class="english">Course project · Reproduction</p>
    <h1>Reproducing<br/>SteerViT</h1>
    <p class="sub">We retrained the steering layers and tested attention and retrieval.</p>
    <p class="resources"><strong>24M</strong> image–text views<br/><b>16 × A100</b> GPUs &nbsp;·&nbsp; <b>4 h 48 min</b></p>
  </div>
  <div class="twins">
    <figure><img src="/photos/grey.png" alt="Attention on the gray umbrella"/><figcaption>“grey umbrella”</figcaption></figure>
    <figure class="after1"><img src="/photos/rainbow.png" alt="Attention on the multicolored umbrella"/><figcaption><strong>“rainbow umbrella”</strong></figcaption></figure>
  </div>
</div>

<!--
0:40
The original result is that a prompt should change visual similarity. We trained our own steering layers to check that claim, starting with the grey umbrella.

[Click] Changing a single word should move attention to the other umbrella. We kept DINOv2 and RoBERTa frozen. Training on 2.18 million COCO and Visual Genome pairs took 125,000 steps at batch size 192. That matches the paper’s 24 million positive views. Our BF16 run used 16 A100s for about 77 GPU-hours.

Source — Report §§2.2 and 5.1. Run logs in outputs/repro_dinov2_base_16gpu_bf16/logs cover 08:38:10 to 13:26:26 UTC on December 6, 2026.
-->

---
layout: oral
stage: Attention Visualization
title: "The prompt selects the right umbrella"
part: "Reproduction"
clicks: 2
---

# The prompt selects the right umbrella

<p class="lead">We average <strong>[CLS]-to-patch self-attention</strong> across all heads in the final layer.</p>

<ReproMarket />

<p class="market-takeaway after2">One word moves attention <strong>from one umbrella to the other</strong>.</p>

<!--
0:35
For each patch, we average the attention it receives from the [CLS] token across heads in the last layer. We suppress attention sinks, normalize each map and upsample it to the image size. Warmer colors show stronger attention within that image.

[Click] The frozen encoder gives a lot of attention to the food in the foreground.

[Click] Watch how the word before umbrella changes the answer. Grey takes us to the left, rainbow to the right. We can also move attention off the umbrellas altogether and onto the man in red. Now let’s see if that changes the nearest neighbors.

Source — Project report, §2.2, Fig. 3a, reproduced 125k checkpoint.
-->

---
layout: oral
stage: Conditional retrieval
title: "Steering retrieves the bottle across kitchens"
part: "Reproduction"
clicks: 2
---

# Steering retrieves the bottle across kitchens

<div class="match">
  <figure>
    <img src="/photos/kitchen-18.jpg" alt="Query kitchen photo with a green glass bottle of olive oil beside the sink" />
    <figcaption>Query · <strong>“olive oil”</strong></figcaption>
  </figure>
  <div>
    <div class="after1">
      <div class="hit-label">
        <span>DINOv2 · Similar cabinets</span>
        <em>0 / 4 hits</em>
      </div>
      <div class="hits">
        <img src="/photos/kitchen-22.jpg" alt="Rank 1 DINOv2 miss: same cabinet layout with green towel" />
        <img src="/photos/kitchen-21.jpg" alt="Rank 2 DINOv2 miss: same cabinet layout with pizza" />
        <img src="/photos/kitchen-20.jpg" alt="Rank 3 DINOv2 miss: same cabinet layout with blender" />
        <img src="/photos/kitchen-19.jpg" alt="Rank 4 DINOv2 miss: same cabinet layout with apples" />
      </div>
    </div>
    <div class="after2">
      <div class="hit-label">
        <span><strong>Our reproduction</strong> · Olive oil</span>
        <strong>4 / 4 hits</strong>
      </div>
      <div class="hits">
        <img src="/photos/kitchen-23.jpg" alt="Rank 1 reproduced hit: olive oil bottle on white kitchen counter" />
        <img src="/photos/kitchen-24.jpg" alt="Rank 2 reproduced hit: olive oil bottle beside stainless sink" />
        <img src="/photos/kitchen-25.jpg" alt="Rank 3 reproduced hit: olive oil bottle on sunlit windowsill" />
        <img src="/photos/kitchen-26.jpg" alt="Rank 4 reproduced hit: olive oil bottle in wooden kitchen" />
      </div>
    </div>
  </div>
</div>

<!--
0:50
Does shifting attention actually change image retrieval? Here is a real CORE Kitchen query containing a green glass bottle of olive oil beside the sink, with images from the same source ID excluded.

[Click] Look at unsteered DINOv2’s top four neighbors from left to right in rank order. Every single one comes from the same wooden cabinet and sink setup—swapping in a green towel, pizza, a blender, or apples—and zero out of four contain olive oil. Global scene layout dominates.

[Click] Now steer our reproduced model with the exact CORE prompt “the green glass bottle of olive oil.” All four top neighbors are completely different kitchens—white island, tiled steel sink, dark wood window, classic cabinets—and four out of four contain the olive oil bottle.

Source — Project report, §2.2, Fig. 3b. This selected CORE example illustrates the effect. The full test follows.
-->

---
layout: oral
stage: Main result
title: "We reproduced the 96% retrieval result"
part: "Reproduction"
clicks: 2
---

# We reproduced the 96% retrieval result

<p class="lead"><strong>CORE</strong> pairs a query image with an object prompt. The model retrieves other images of the same scene type that contain the requested object.</p>

<ReproParity />
<p class="endline"><strong>Precision@1</strong> is the share of queries where the first result contains the target.</p>

<!--
0:45
CORE tests whether the model can find a small object in a cluttered scene. Given a kitchen image and the prompt “olive oil,” it ranks other kitchens by visual similarity. We exclude variants of the query photo. A hit means the top result contains olive oil. Across 2,390 queries in six scene categories, unsteered DINOv2 scores 43.81 percent.

[Click] The original paper reports 96.0% global P@1, and running the authors’ official weights through our verified FP32 evaluator gives 96.44%, matching upstream core_eval bit-for-bit on Residential checks.

[Click] Our reproduction reaches 96.07 percent, over 52 percentage points above DINOv2. Let’s look at how the result varies across scenes.

Source — Project report, Table 1 and outputs/eval/repro_comparison_report.md. Equal totals can include different correct queries.
-->

---
src: ./repro-details.md
---

---
layout: oral
title: "Open-world grounding"
clicks: 1
---

<div class="hero chapter">
  <div class="hero-type">
    <p class="english">Extension 1</p>
    <h1>Open-world<br/>grounding</h1>
    <p class="sub">The same prompt can require a location or a “no match” response.</p>
  </div>
  <div class="twins">
    <figure>
      <img src="/photos/kitchen-pair.jpg" alt="Olive oil on the counter to the left of the faucet"/>
      <svg viewBox="0 0 512 512"><path d="M166 238v-26h24M202 212h24v26M166 296v26h24M202 322h24v-26" fill="none" stroke="#52ffd6" stroke-width="5"/></svg>
      <figcaption><strong>Olive oil present</strong></figcaption>
    </figure>
    <figure class="after1"><img src="/photos/kitchen-22.jpg" alt="The same counter without olive oil"/><figcaption>Olive oil absent</figcaption></figure>
  </div>
</div>

<!--
0:20
The prompt is “olive oil.” In this kitchen, the right answer is just to the left of the faucet.

[Click] Keep the prompt and the kitchen, but take away the bottle. The answer should now be “no match.” This is the open-world version of grounding.

Source — Matched CORE variants of kitchen image 60753. The corner marks are an illustration.
-->

---
layout: oral
stage: Problem
title: "The original loss assumes a target exists"
part: "Extension 1 · Visual grounding"
clicks: 2
---

# The original loss assumes a target exists

<GroundAbsent />

<!--
0:50
Here is the first kitchen that DINOv2 retrieved. There is a green towel, but the requested olive oil bottle is absent. A useful model should be able to tell us that.

[Click] The original training objective distributes a fixed amount of probability across the image. It answers which location is best, even when every location is a poor match. On a separate test of missing objects, the released model rejects only 38 percent correctly.

[Click] There is a second issue. One shared gate lets text affect every patch and the whole-image summary. A correct mask alone does not guarantee stable background features. We designed two changes, one for each problem.

Source — Project report, §3.1 & Table 2.
-->

---
layout: oral
stage: Method
title: "Patch-only steering protects global features"
part: "Extension 1 · Visual grounding"
clicks: 2
---

# Patch-only steering protects global features

<Steering local />

<!--
0:50
To stop feature drift without adding heavy decoders, we decouple global and local updates inside the frozen ViT. First, cross-attention writes only into spatial patch tokens, skipping [CLS] completely so language can never overwrite the global summary directly.

[Click] The summary still learns about the prompt by reading the patches. We teach it where to look and ask it to resemble the representation of a crop containing just the target.

[Click] Each patch gets its own adjustment. We also reward background patches for staying close in direction to their original features. At an object boundary that reward scales with the fraction of background. This helps control where a change happens. We also need to handle the case where nothing matches.

Source — Project report, §4.1, Fig. 5a and Fig. 6b.
-->

---
layout: oral
stage: Calibration
title: "Learning to reject absent targets"
part: "Extension 1 · Visual grounding"
clicks: 2
---

# Learning to reject absent targets

<GroundCalib />

<!--
0:50
Let’s return to the kitchens. These are test images illustrating what we want the model to learn. During training we deliberately include prompts that do not match the scene.

[Click] We add a learnable option outside the patch grid. For an absent object, the training signal rewards putting probability on that option. The model can now express that none of these patches fits.

[Click] What if a small bottle really is there? It covers very little of the image. A separate presence check looks at the highest patch score, so one strong piece of evidence can count even for a small target. The highlighted patch is an illustration, not a measured prediction.

Source — Project report, §4.1 (area-invariant absent-target calibration).
-->
