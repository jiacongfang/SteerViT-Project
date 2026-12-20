<script setup>
defineProps({ local: Boolean })
const positions = [215, 322, 429, 536, 643, 750]
</script>

<template>
  <svg
    v-if="!local"
    viewBox="0 0 1012 360"
    style="margin-top:26px"
    role="img"
    aria-label="Frozen 12-block DINOv2 vision encoder with zero-initialized gated text cross-attention interleaved before the six odd-numbered blocks."
  >
    <image href="/photos/cat.jpg" x="0" y="148" width="148" height="148" />
    <path d="M158 222H856l-12-9m12 9-12 9" stroke="#627481" stroke-width="3" fill="none" />
    <g v-for="index in 12" :key="index" :transform="`translate(${223 + (index - 1) * 53.5} 169)`">
      <rect width="31" height="106" rx="3" fill="#edf1f2" stroke="#697c84" stroke-width="1.7" />
      <path v-for="line in 4" :key="line" :d="`M8 ${19 * line + 5}h15`" stroke="#8b999e" stroke-width="2" />
    </g>
    <text x="526" y="316" text-anchor="middle" style="font-size:23px">Frozen DINOv2 ViT-B/14 · 12 blocks</text>

    <g transform="translate(874 188)" fill="#506978">
      <rect
        v-for="(height, index) in [20, 47, 64, 37, 16, 46, 27, 55, 45, 23, 58, 16]"
        :key="index"
        :x="index * 11"
        :y="35 - height / 2"
        width="7"
        :height="height"
        rx="2"
      />
    </g>
    <text x="938" y="294" text-anchor="middle" style="font-size:21px">Visual features</text>
    <text x="938" y="320" text-anchor="middle" class="label">patches + [CLS]</text>

    <g class="after1">
      <text x="0" y="68" class="key" style="font-size:22px">“remote control”</text>
      <path d="M196 60H741" stroke="#00734e" stroke-width="3" />
      <text x="472" y="32" class="key" text-anchor="middle" style="font-size:21px">Frozen RoBERTa + trainable MLP</text>
      <g v-for="position in positions" :key="position" :transform="`translate(${position - 9} 60)`">
        <path d="M0 0V152l-6-9m6 9 6-9" stroke="#00734e" fill="none" stroke-width="2.6" />
        <circle r="4" fill="#00734e" />
        <g class="after2">
          <circle cy="72" r="13.5" fill="#fff" stroke="#00734e" stroke-width="3" />
          <path d="M-7.5 79 7.5 65" stroke="#00734e" stroke-width="3.4" />
        </g>
      </g>
      <text x="772" y="66" class="key" style="font-size:22px">Cross-attention</text>
      <text x="772" y="92" class="label">before 6 odd blocks</text>
      <g class="after2">
        <text x="772" y="138" class="key" style="font-size:21px">Zero-init scalar gates</text>
      </g>
    </g>
  </svg>

  <div v-else class="split" style="grid-template-columns:550px 1fr;gap:42px;margin-top:28px">
    <svg
      viewBox="0 0 550 356"
      role="img"
      aria-label="Schematic of decoupled steering: cross-attention updates patch tokens only, the [CLS] token aggregates steered patches through frozen self-attention, and a zero-initialized per-token gate modulates updates across patches."
    >
      <image href="/photos/market.png" width="270" height="270" x="114" y="52" />
      <g stroke="white" stroke-width="1.5" opacity=".88">
        <path v-for="index in 5" :key="index" :d="`M114 ${52 + 45 * index}h270 M${114 + 45 * index} 52v270`" />
      </g>

      <text x="249" y="27" text-anchor="middle" class="key" style="font-size:23px">“rainbow umbrella”</text>
      <path d="M294 34 Q320 48 312 84l-7-9m7 9 7-9" stroke="#00734e" stroke-width="3.6" fill="none" />

      <g class="after1">
        <path
          d="M254 78Q426 70 462 154M340 118Q426 106 466 156M340 208Q400 242 465 196"
          fill="none"
          stroke="#1d323c"
          stroke-width="2.4"
          stroke-dasharray="6 5"
        />
        <circle cx="482" cy="178" r="42" fill="white" stroke="#1d323c" stroke-width="2.5" />
        <text x="482" y="186" text-anchor="middle" class="heavy" style="font-size:24px">CLS</text>
        <text x="482" y="252" text-anchor="middle" class="label" style="font-size:20px">Global token</text>
      </g>

      <g class="after2">
        <rect x="248" y="51" width="92" height="92" stroke="#00e096" stroke-width="4.5" fill="none" />
        <path d="M104 54H72v88H104M104 166H72v154H104" fill="none" stroke="#6e8187" stroke-width="2" />
        <text x="62" y="105" text-anchor="end" class="key" style="font-size:20px">Steer</text>
        <text x="62" y="250" text-anchor="end" class="label" style="font-size:20px">Keep</text>
      </g>
    </svg>

    <div class="lines" style="gap:26px">
      <div>
        <h2>Patch-only <strong>cross-attention</strong></h2>
        <p>Text modulates spatial patches while bypassing the <b>[CLS]</b> token.</p>
      </div>
      <div class="after1">
        <h2>Indirect <strong>[CLS]</strong> routing</h2>
        <p>Frozen self-attention pools steered patches toward the target crop.</p>
      </div>
      <div class="after2">
        <h2>Per-token <strong>gating</strong></h2>
        <p>Zero-initialized token gates (+0.04% params) limit background updates.</p>
      </div>
    </div>
  </div>
</template>
