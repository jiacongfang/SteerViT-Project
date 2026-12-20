---
layout: oral
title: Steerable Visual Representations
clicks: 1
---

<div class="hero">
  <div class="hero-type">
    <p class="english">Ruthardt et al. · ECCV 2026 Oral</p>
    <h1>Steerable Visual<br/>Representations</h1>
    <p class="sub">Reproducing SteerViT and extending it<br/>to open-world grounding and local editing</p>
    <div class="byline">
      Jiacong Fang &nbsp;·&nbsp; Yubin Ke
      <p>Peking University · Vision and Language</p>
    </div>
  </div>
  <AnnotatedCat />
</div>

<!--
0:30
Take a second to look at this picture. What caught your eye first? I suspect most of us saw the cat.

[Click] Now look for the remote. It was there the whole time. A few words just changed which part of the same picture mattered to you. Can we give a vision encoder that ability? We studied the original SteerViT paper, reproduced its key experiment and then tried to control what happens to everything outside the target.
-->

---
layout: oral
part: "SteerViT · Original work"
stage: Motivation
title: Visual salience can miss the target
clicks: 3
---

# Visual salience can miss the target

<p class="lead">Final-layer [CLS] attention shows which patches the model focuses on.</p>
<div class="quartet">
  <figure>
    <img src="/photos/heat-dino.png" alt="DINOv2 attends to the cat’s face"/>
    <figcaption>DINOv2</figcaption>
  </figure>
  <figure class="after1">
    <img src="/photos/heat-cat.png" alt="Attention moves over the cat’s body"/>
    <figcaption><strong>“cat”</strong></figcaption>
  </figure>
  <figure class="after2">
    <img src="/photos/heat-remote.png" alt="Attention moves to the remote"/>
    <figcaption><strong>“remote control”</strong></figcaption>
  </figure>
  <figure class="after3">
    <img src="/photos/heat-books.png" alt="Attention moves to the shelf at the right"/>
    <figcaption style="font-size:22px"><strong>“shelf full of books”</strong></figcaption>
  </figure>
</div>
<p class="endline after3">SteerViT shifts attention by changing <strong>only the prompt</strong>.</p>

<!--
0:45
On the left is DINOv2, a model trained to extract useful visual patterns from images. The bright regions show which patches its summary token attends to most. Here, the face wins. The model has no input telling it what we want.

[Click] The original authors kept the visual backbone frozen and added a way to read a prompt. Asking for the cat draws attention across its body.

[Click] Watch the lower left. A small remote can now dominate the map.

[Click] With the bookshelf prompt, the bright spot moves to the far right. That is a neat visualization. How would we tell whether the representation itself changed in a useful way?

Source — Original SteerViT poster, DINOv2 and SteerViT attention panels.
-->

---
layout: oral
part: "SteerViT · Original work"
stage: Key insight
title: A prompt sets the level of detail
clicks: 2
---

# A prompt sets the level of detail

<PromptTransfer />

<!--
0:50
Suppose I want to find photos of my own mug. I have one example and a gallery. In the original authors’ demonstration, asking for “the mug” brings back three perfectly reasonable mugs. Only the second one is mine.

[Click] Adding “white” moves my mug to first place. The other two are still different mugs.

[Click] Describe the material, black dots and rim. Now all three show the same mug. We have changed the level of similarity from category to instance, without fine-tuning on my mug. That is the payoff of steering the visual representation. The paper also transfers the same idea to finding defects in industrial images.

Source — Original SteerViT conference poster, personalization example. The counts describe this one example.
-->

---
layout: oral
part: "SteerViT · Original work"
stage: Model comparison
title: SteerViT brings language into the encoder
clicks: 3
---

# SteerViT brings language into the encoder

<Paradigms />

<!--
0:50
Trace where the two signals meet. A plain vision transformer, or ViT, takes an image and returns features. It has no language input.

[Click] CLIP can compare a picture with many captions. It encodes them separately, so changing the caption changes the score while the image vector stays fixed.

[Click] A typical multimodal language model feeds image features into a language model. Vision helps it produce an answer.

[Click] SteerViT reverses the direction. Words enter the visual encoder while it processes the image. The result is still a visual representation, and we can pass it to a retrieval system or a segmentation model. This distinction matters because it lets us ask two questions about the same output.
-->

---
layout: oral
part: "SteerViT · Original work"
stage: Original results
title: Steerability vs. representation quality
clicks: 3
---

<div class="paper-figure">
  <figure>
    <img src="/photos/pareto_plot.png" alt="Original Figure 1. SteerViT lies near the top right of the retrieval and representation quality plot."/>
  </figure>
  <div>
    <h1>Steerability vs.<br/>representation quality</h1>
    <p class="after1"><b>Higher</b> means better retrieval of the requested object.</p>
    <p class="after2"><b>Farther right</b> means better classification and segmentation.</p>
    <p class="after3">The <strong>green curve</strong> shows one model at different steering strengths.</p>
  </div>
</div>

<!--
0:45
Here is the authors’ comparison. Start with DINOv2, the blue point at the lower right.

[Click] Moving up means better retrieval of the requested object. The orange points are open-vocabulary localizers. They can find what you name.

[Click] Moving right means stronger classification and segmentation. On that measure the orange points lag behind DINOv2. The multimodal language models in red sit in between.

[Click] Look at the green curve. With language switched off we start at DINOv2. Turning up the language signal moves the model upward with relatively little horizontal movement. This is the original paper's result on its chosen tasks. We will later see where that picture changes.

Source — Ruthardt et al., Steerable Visual Representations project page, Figure 1, original pareto_plot.png.
-->

---
layout: oral
part: "SteerViT · Original work"
stage: Method
title: Gated cross-attention in a frozen ViT
clicks: 2
---

# Gated cross-attention in a frozen ViT

<Steering />

<p class="endline after2">Each gate starts <strong>closed</strong>. Training learns how much text to let in.</p>

<!--
0:55
Follow the image from left to right. Each gray bar is a block of DINOv2. Its pretrained weights stay fixed. The model keeps one vector per image patch and a summary vector for the whole image, called CLS.

[Click] A frozen RoBERTa model processes the prompt. A learned projection makes the words readable by the vision model. In every other block, visual tokens can look up relevant words through cross-attention before they interact with each other.

[Click] Each injection passes through a learned gate. At initialization all gates are closed, so the encoder behaves just like DINOv2. Training opens them. At inference, we can scale their effect to move along the green curve.

Source — Original paper, method. Around 21 million trainable parameters for the base model.
-->

---
layout: oral
part: "SteerViT · Original work"
stage: Training
title: Patch masks provide the supervision
clicks: 3
---

# Patch masks provide the supervision

<div class="training">
  <figure>
    <img src="/photos/umbrellas.png" alt="Several people carry red umbrellas"/>
    <figcaption style="font-size:22px;margin-top:10px">“red umbrella in back on left”</figcaption>
  </figure>
  <figure class="after1">
    <svg viewBox="0 0 640 299" role="img" aria-label="The ground-truth annotation picks out the left umbrella">
      <defs>
        <mask id="umbrella-target" style="mask-type:luminance">
          <image href="/photos/umbrella-mask.png" width="640" height="299"/>
        </mask>
        <pattern id="patch-tiles" width="26.667" height="27.18" patternUnits="userSpaceOnUse">
          <path d="M26.667 0H0V27.18" fill="none" stroke="white" stroke-width="1.5" opacity=".48"/>
        </pattern>
      </defs>
      <rect width="640" height="299" fill="#141c20"/>
      <image href="/photos/umbrellas.png" width="640" height="299" opacity=".25"/>
      <image href="/photos/umbrellas.png" width="640" height="299" mask="url(#umbrella-target)"/>
      <rect width="640" height="299" fill="url(#patch-tiles)"/>
    </svg>
    <figcaption style="font-size:22px;margin-top:10px"><strong>Target weights <i>q</i><sub>i</sub></strong> from mask overlap</figcaption>
  </figure>
</div>

<div class="objectives patch-loss">
<div class="after2">

**Predict a distribution over patches**

$$
p_i = \operatorname{softmax}_i\!\left(w^\top z_i + b\right)
$$

</div>
<div class="after3">

**Match the mask distribution**

$$
\mathcal{L}_{\mathrm{seg}} = -\sum_i q_i \log p_i
$$

</div>
</div>

<p class="loss-summary after3"><strong>Soft cross-entropy</strong> encourages each patch’s probability to match its share of the target area.</p>

<!--
1:10
How would you teach this model what “in back on left” means? Several umbrellas are red, so color alone will not solve the problem.

[Click] Here is a real training image and referring mask from COCO. Each visual patch receives a target weight q_i proportional to its overlap with the marked umbrella, normalized to sum to one across the image grid.

[Click] Now look at the left equation. A linear head reads each patch feature and returns one score. A softmax across all patches turns those scores into a distribution. The predicted share for patch i is p_i.

[Click] The right equation rewards the model for placing probability on the annotated umbrella. We train the text projection, the six gated cross-attention layers and this linear head, about 21 million parameters. Both backbones stay frozen. There is no retrieval loss or direct supervision of the image summary. The surprise is how much retrieval improves anyway.

Source — SteerViT training set, COCO_train2014_000000137202, expression and original annotation; spatial soft cross-entropy objective from Ruthardt et al. (ECCV 2026 Oral).
-->
