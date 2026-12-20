---
layout: oral
title: "Local image editing"
clicks: 1
---

<div class="hero chapter">
  <div class="hero-type">
    <p class="english">Extension 2</p>
    <h1>Local image<br/>editing</h1>
    <p class="sub">Change the drink to wine while preserving the sea and sky.</p>
  </div>
  <div class="twins">
    <figure><img src="/photos/drink.png" alt="Original drink on the beach"/><figcaption>Source image</figcaption></figure>
    <figure class="after1"><img src="/photos/drink-norm.png" alt="A wine glass in the same scene"/><figcaption><strong>Our edit</strong></figcaption></figure>
  </div>
</div>

<!--
0:15
We can now locate a drink. Can that same representation help us edit it?

[Click] We want the drink to change to wine while the sea and sky stay the same.
-->

---
layout: oral
stage: Framework
title: Steer-RAE edits from an image and a prompt
part: "Extension 2 · Local editing"
clicks: 3
---

# Steer-RAE edits from an image and a prompt

<p class="lead"><strong>“Change the drink to wine.”</strong> &nbsp; No user-drawn mask required.</p>
<EditorPipeline />

<!--
0:45
Start with the beach photo and the instruction. A representation autoencoder, or RAE, turns the source into a grid of visual features. We keep this original grid available throughout.

[Click] In the upper branch we steer the RAE’s own SigLIP 2 encoder with the instruction. It predicts a soft map of where changes are allowed.

[Click] In the lower branch a diffusion transformer samples a proposed edit from the source, noise, the instruction and steering features. Both stages share one Qwen text model. The proposal can still change more than the drink.

[Click] After sampling we use the map to blend the proposal with the original features. The decoder runs just once. This whole design depends on the features outside the glass staying useful. Let’s check what that requires.

Source — Course report Figure 5b and Section 4.2. The token grids are explanatory sketches. The source and result are from the same PIE-Bench example.
-->

---
layout: oral
stage: Diagnosis
title: "Decoding reveals background drift"
part: "Extension 2 · Local editing"
clicks: 2
---

# Decoding reveals background drift

<p class="lead">A representation autoencoder (RAE) turns patch features back into pixels.</p>
<div class="triptych" style="margin-top:24px">
  <figure>
    <img src="/photos/monitor-gt.png" alt="Desk with the right monitor outlined in green"/>
    <figcaption>“Right monitor”</figcaption>
  </figure>
  <figure class="after1">
    <img src="/photos/native.png" alt="Reconstruction of the desk without steering"/>
    <figcaption>Without steering</figcaption>
  </figure>
  <figure class="after2">
    <img src="/photos/drift.png" alt="Steering washes out the desk and distorts both displays"/>
    <figcaption><em>Unanchored steering</em></figcaption>
  </figure>
</div>

<!--
0:40
Before asking for an edit, we tested what steering alone does to a scene. We moved steering to Scale-RAE’s own vision encoder, SigLIP 2. Its frozen decoder can turn those features back into a picture. The green outline marks what we mean by “right monitor.”

[Click] First, here is the reconstruction without steering. Compare everything else to this image, since the decoder itself loses some detail.

[Click] Now we simply name the right monitor. Look at the left screen and the papers on the desk. Both wash out. We haven’t even asked for an edit yet.

Source — Project report, §3, Fig. 4.
-->

---
layout: oral
stage: Training
title: "Anchoring preserves background features"
part: "Extension 2 · Local editing"
clicks: 2
---

# Anchoring preserves background features

<div class="diag" style="margin:12px auto 0;max-width:890px">
  <section>
    <h2>Unanchored steering</h2>
    <div><img src="/photos/drift.png" alt="Washed-out desk"/><p class="caption">Reconstruction</p></div>
    <div><img src="/photos/drift-map.png" alt="Bright patches across the entire scene"/><p class="caption">Feature drift</p></div>
  </section>
  <section class="after1">
    <h2><strong>With a background anchor</strong></h2>
    <div><img src="/photos/anchor.png" alt="The desk and the left monitor regain contrast"/><p class="caption">Reconstruction</p></div>
    <div><img src="/photos/anchor-map.png" alt="Most of the feature movement is now on the right monitor"/><p class="caption">Feature drift</p></div>
  </section>
</div>
<div class="rae-loss after2">

$$
\mathcal L_{\mathrm{bg}}^{\mathrm{RAE}} =
\operatorname{MSE}\big(Z_{1,B},\,\operatorname{sg}(Z_{0,B})\big)
$$

<p>Match the original features on <strong>pure background patches</strong> only.</p>
</div>
<p class="endline after2" style="bottom:24px">Background PSNR across 200 images &nbsp; 16.01 → <strong>24.11 dB</strong></p>

<!--
0:55
Brighter patches show where features moved more. On the left, almost the whole map lights up. As a check, we swapped just the background tokens back to their original values. That removed 88 percent of the squared reconstruction error in the background.

[Click] So we changed training. On patches entirely outside the labeled object, we penalize the distance from the original, unsteered features. This anchor adds no parameters. Look at the right monitor on the new map, and check the contrast on the desk.

[Click] With the stronger loss, background PSNR improved by eight decibels across 200 images. Higher means a closer match to the unsteered reconstruction. Now we have a useful clue about where to edit.

Source — Project report, §3 token swap (88.4%), §4.2, Fig. 4 and Table 3, unanchored versus loss-only weight 5.
-->

---
layout: oral
stage: Inference
title: "The spatial gate blends features after sampling"
part: "Extension 2 · Local editing"
clicks: 3
---

# The spatial gate blends features after sampling

<p class="lead">In the glass, keep the edit. In the sky, keep the source.</p>
<LatentBlend />
<p class="endline after3">Blend <strong>before decoding</strong> so the editor never pastes pixels together.</p>

<!--
0:45
Let’s zoom in on the blend. Each square stands for one feature token. The colors illustrate its contents. Follow the blue sky along the top.

[Click] Green marks the places the steerer thinks we should change.

[Click] The generated proposal contains wine, but it has also tinted the sky.

[Click] After sampling, the gate favors the proposal inside the glass and the source in the sky. At the boundary it mixes the two. We compare two gate variants. Balanced uses a shifted sigmoid. Normalized rescales the map by its peak. The decoder runs once.

Source — Project report, §4.2, unified editor diagram and latent residual gating equation. Qwen2.5-1.5B is frozen for Stage 1 and adapted with LoRA for Stage 2. The grids are schematic.
-->

---
layout: oral
stage: Results
title: "The sky retains its color after a local edit"
part: "Extension 2 · Local editing"
clicks: 2
---

# The sky retains its color after a local edit

<p class="lead">PIE-Bench · “Change the drink to wine.”</p>
<div class="triptych" style="margin-top:24px">
  <figure>
    <img src="/photos/drink.png" alt="A bright red drink on a beach under a blue sky"/>
    <figcaption>Source</figcaption>
  </figure>
  <figure class="after1">
    <img src="/photos/drink-dit.png" alt="Dark wine in the glass with a pale sky and faded water"/>
    <figcaption>Unsteered DiT</figcaption>
  </figure>
  <figure class="after2">
    <img src="/photos/drink-norm.png" alt="Dark red wine with much of the original blue sky and turquoise water preserved"/>
    <figcaption><strong>Ours · Normalized gate</strong></figcaption>
  </figure>
</div>

<!--
0:30
Here is the actual example from PIE-Bench. The instruction concerns the glass. Keep your eyes on the sky.

[Click] The unsteered editor puts dark liquid in the glass, but the sky fades and the turquoise water almost disappears.

[Click] With anchoring and the Normalized gate, we still get a wine glass, and much more of that blue survives. Look closely at the straw. The edit is still imperfect. These are two complete systems, so we cannot attribute the entire difference to a single component.

Source — Project report, Fig. 7, PIE-Bench example 124000000009. The middle image is the unsteered in-context DiT.
-->

---
layout: oral
stage: Results
title: "The station sign survives the color edit"
part: "Extension 2 · Local editing"
clicks: 2
---

# The station sign survives the color edit

<p class="lead">“Change the front red train to a bright blue locomotive.”</p>
<div class="triptych detail-triptych">
  <figure>
    <img src="/photos/train.png" alt="Red locomotive under a station sign"/>
    <img src="/photos/train-sign.png" alt="Detail of the original station lettering"/>
    <figcaption>Source</figcaption>
  </figure>
  <figure class="after1">
    <img src="/photos/train-dit.png" alt="Blue train with distorted text above it"/>
    <img src="/photos/train-dit-sign.png" alt="Letters distorted by the unsteered editor"/>
    <figcaption>Unsteered DiT</figcaption>
  </figure>
  <figure class="after2">
    <img src="/photos/train-norm.png" alt="Blue train with darker sign"/>
    <img src="/photos/train-norm-sign.png" alt="Original lettering better preserved by the normalized gate"/>
    <figcaption><strong>Ours · Normalized gate</strong></figcaption>
  </figure>
</div>

<!--
0:35
The instruction only asks us to change the locomotive. The station sign gives us a much harder test of preservation than a smooth patch of sky. Each strip shows exactly the same crop enlarged.

[Click] Look at the middle strip. The unsteered editor changes the color of the letters and rewrites parts of the sign.

[Click] The gated version keeps more of the original lettering and color, although some edges are still soft. The front of the train also changes shape. This example shows how we can inspect a local improvement while still seeing limitations in the edit itself.

Source — Project report, Figure 7, row 4. Multi-instance COCO.
-->

---
layout: oral
stage: Limitation
title: "Edits can spill onto a similar object"
part: "Extension 2 · Local editing"
clicks: 2
---

# Edits can spill onto a similar object

<p class="lead">“Change the couch the man sits on to bright purple.”</p>
<div class="quartet" style="margin-top:29px">
  <figure>
    <img src="/photos/sofa.png" alt="Black-and-white room with a man on the central couch and another seat at left"/>
    <figcaption>Source</figcaption>
  </figure>
  <figure class="after1">
    <img src="/photos/sofa-dit.png" alt="The room and the man take on a brown cast"/>
    <figcaption>Unsteered DiT</figcaption>
  </figure>
  <figure class="after2">
    <img src="/photos/sofa-balanced.png" alt="Vivid purple couch, plus unwanted purple on the seat at left"/>
    <figcaption><strong>Ours · Balanced</strong></figcaption>
  </figure>
  <figure class="after2">
    <img src="/photos/sofa-norm.png" alt="A paler purple couch and a mostly grayscale room, with purple still visible on the left seat"/>
    <figcaption><strong>Ours · Normalized</strong></figcaption>
  </figure>
</div>
<p class="endline after2">The shelves stay gray, but <em>purple spills onto the other seat.</em></p>

<!--
0:45
Now there are two similar objects. The instruction is to make the couch the man sits on bright purple. What should happen to the seat on the far left?

[Click] With the unsteered DiT, even the walls and bookshelves turn brown.

[Click] Both gated versions bring the shelves much closer to gray. Balanced gives a stronger purple. Normalized is more restrained. But both still color the other seat. A sixteen by sixteen feature grid makes precise boundaries difficult, and the model can still confuse similar objects. Preserving the room and picking the right instance are different tests.

Source — Project report, Fig. 7, multi-instance COCO, and §6 on spatial resolution.
-->
