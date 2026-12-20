<template>
  <svg viewBox="0 0 1012 446" style="margin-top:16px" role="img" aria-label="How image and text interact in DINOv2, CLIP, a multimodal LLM, and SteerViT">
    <g class="headings">
      <text x="0" y="21">Model</text>
      <text x="212" y="21">Information flow</text>
      <text x="750" y="21">Output</text>
    </g>
    <path d="M0 34H1012M0 126H1012M0 232H1012M0 338H1012" stroke="#d1d9d8" stroke-width="1.5"/>
    <g transform="translate(0 76)">
      <text class="heavy" y="8">DINOv2</text>
      <text x="212" y="4">Image</text>
      <path d="M294-4H338m-9-8 9 8-9 8"/>
      <rect x="350" y="-26" width="116" height="44" rx="5"/>
      <text x="408" y="4" class="block-name">ViT</text>
      <path d="M478-4H708m-10-9 10 9-10 9"/>
      <text x="595" y="30" class="hint">no language input</text>
      <text x="750" y="8">Fixed image features</text>
    </g>
    <g class="after1">
      <g transform="translate(0 175)">
        <text class="heavy" y="9">CLIP / SigLIP</text>
        <text x="212" y="-12">Image</text>
        <text x="212" y="27" class="secondary">Text</text>
        <path d="M291-20H327m-8-7 8 7-8 7M291 19H327m-8-7 8 7-8 7"/>
        <rect x="337" y="-37" width="107" height="34" rx="4"/>
        <rect x="337" y="2" width="107" height="34" rx="4" style="fill:#f5f7f7;stroke:#88999f"/>
        <text x="390" y="-12" class="block-name">ViT</text>
        <text x="390" y="26" class="hint">Text Enc</text>
        <path d="M453-20H500L522-3M453 19H500L522 3M568 0H708m-10-9 10 9-10 9"/>
        <circle cx="545" r="22" fill="white" stroke="#697c84" stroke-width="2"/>
        <text x="545" y="6" class="similarity">sim</text>
        <text x="611" y="43" class="hint">late fusion after ViT</text>
        <text x="750" y="8">Similarity score</text>
      </g>
    </g>
    <g class="after2">
      <g transform="translate(0 282)">
        <text class="heavy" y="8">Multimodal LLM</text>
        <text x="212" y="6">Image</text>
        <path d="M294-2H327m-8-7 8 7-8 7M442-2H481m-8-7 8 7-8 7M629-2H708m-10-9 10 9-10 9"/>
        <rect x="337" y="-22" width="95" height="40" rx="5"/>
        <text x="384" y="6" class="block-name">ViT</text>
        <rect x="491" y="-22" width="128" height="40" rx="5" style="fill:#f5eef7;stroke:#805593"/>
        <text x="555" y="6" class="block-name" style="fill:#774889">LLM</text>
        <text x="634" y="-30" class="prompt" style="fill:#774889">Text</text>
        <path d="M623-37H555V-23m-6-7 6 7 6-7" style="stroke:#805593"/>
        <text x="555" y="44" class="hint">vision feeds language</text>
        <text x="750" y="8">A written answer</text>
      </g>
    </g>
    <g class="after3">
      <g transform="translate(0 391)">
        <text class="key" y="8">SteerViT</text>
        <text x="212" y="6">Image</text>
        <path d="M294-2H334m-9-8 9 8-9 8M606-2H708m-10-9 10 9-10 9"/>
        <rect x="345" y="-23" width="250" height="42" rx="5" style="fill:#e9f5ef;stroke:#00734e;stroke-width:2.5"/>
        <text x="470" y="6" class="block-name key">Frozen ViT</text>
        <text x="357" y="-32" class="prompt key">Text</text>
        <path d="M412-39H566M427-39V-24m-6-7 6 7 6-7M496-39V-24m-6-7 6 7 6-7M566-39V-24m-6-7 6 7 6-7"/>
        <text x="470" y="45" class="hint key">early fusion inside ViT</text>
        <text x="750" y="8" class="key">Steerable features</text>
      </g>
    </g>
  </svg>
</template>

<style scoped>
svg .headings text { fill: var(--soft); font-size: 21px; font-weight: 580; }
svg g:not(.headings) text[x="212"] { font-size: 22px; }
svg rect { fill: #edf1f2; stroke: #697c84; stroke-width: 2; }
svg .block-name { text-anchor: middle; font-size: 24px; font-weight: 700; }
svg text.hint, svg text.secondary { fill: #52616b; }
svg text.hint { text-anchor: middle; font-size: 20px; font-weight: 500; }
svg text.similarity { text-anchor: middle; font-size: 17px; fill: #52616b; font-weight: 650; }
svg text.prompt { font-size: 20px; font-weight: 650; }
svg text.hint.key { fill: var(--green); }
g path { stroke: #74838b; stroke-width: 2.6; fill: none; }
g.after3 path { stroke: var(--green); stroke-width: 2.8; }
</style>
