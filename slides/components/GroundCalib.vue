<template>
  <div class="split" style="grid-template-columns:556px 1fr;gap:42px;margin-top:22px">
    <svg
      viewBox="0 0 556 388"
      role="img"
      aria-label="Illustrative olive-oil calibration schematic: when olive oil is absent, spatial softmax can assign probability to a learned no-match logit outside the patch grid; when a small bottle is present, presence is predicted from the maximum image-patch logit."
    >
      <text x="165" y="23" text-anchor="middle" class="key" style="font-size:23px">
        “Olive oil”
      </text>

      <text x="74" y="122" text-anchor="end" class="label" style="font-size:20px">Absent</text>
      <image href="/photos/kitchen-22.jpg" x="88" y="38" width="155" height="155" />
      <g stroke="white" stroke-width="1.3" opacity="0.82">
        <path v-for="line in 4" :key="line" :d="`M88 ${38 + 31 * line}h155 M${88 + 31 * line} 38v155`" />
      </g>

      <g class="after1">
        <path
          d="M251 116H298m-8-7 8 7-8 7"
          fill="none"
          stroke="#00734e"
          stroke-width="3.2"
        />
        <text x="312" y="109" class="key">No-match logit</text>
        <text x="312" y="136" class="label">outside the patch grid</text>
      </g>

      <g class="after2">
        <text x="74" y="304" text-anchor="end" class="label" style="font-size:20px">Present</text>
        <image href="/photos/kitchen-23.jpg" x="88" y="220" width="155" height="155" />
        <g stroke="white" stroke-width="1.3" opacity="0.82">
          <path v-for="line in 4" :key="line" :d="`M88 ${220 + 31 * line}h155 M${88 + 31 * line} 220v155`" />
        </g>

        <rect
          x="181"
          y="313"
          width="31"
          height="31"
          fill="rgba(0,224,150,0.18)"
          stroke="#00e096"
          stroke-width="4"
        />

        <path
          d="M214 329H298m-8-7 8 7-8 7"
          fill="none"
          stroke="#00734e"
          stroke-width="3.2"
        />

        <text x="312" y="320" class="key">Peak patch logit</text>
        <text x="312" y="347" class="label">illustrative target patch</text>
      </g>
    </svg>

    <div class="lines" style="gap:24px">
      <div>
        <h2>Disjoint negative prompts</h2>
        <p>Pair training images with expressions from other scenes.</p>
      </div>
      <div class="after1">
        <h2>Learned <strong>no-match</strong> logit</h2>
        <p>Added to spatial softmax so absent queries leave patch probabilities low.</p>
      </div>
      <div class="after2">
        <h2>Area-invariant <strong>peak logit</strong></h2>
        <p>Image-level presence checks the highest patch logit, preserving small targets.</p>
      </div>
    </div>
  </div>
</template>
