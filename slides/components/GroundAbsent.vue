<template>
  <div class="absent" style="grid-template-columns:444px 1fr;gap:49px;margin-top:20px">
    <svg viewBox="0 0 444 420" role="img" aria-label="Olive oil is absent in this kitchen scene. The outlined patch illustrates a false positive under spatial softmax, not a measured model output, and the left bracket indicates that a shared scalar gate can perturb features across all patches.">
      <text x="249" y="24" text-anchor="middle" class="risk" style="font-size:22px">“Olive oil” · absent</text>
      <image href="/photos/kitchen-22.jpg" x="78" y="42" width="342" height="342"/>
      <g class="after1">
        <path v-for="line in 5" :key="line" :d="`M78 ${42+line*57}h342M${78+line*57} 42v342`" stroke="white" stroke-width="1.5" opacity=".76"/>
        <rect x="249" y="213" width="57" height="57" stroke="var(--rust)" fill="var(--rust)" fill-opacity=".22" stroke-width="4"/>
        <text x="249" y="414" text-anchor="middle" class="risk" style="font-size:20px">Illustrative false positive</text>
      </g>
      <g class="after2">
        <path d="M67 43H45v340h22" fill="none" stroke="var(--rust)" stroke-width="2.6"/>
        <text transform="translate(30 212) rotate(-90)" text-anchor="middle" class="risk" style="font-size:20px">All patches can drift</text>
      </g>
    </svg>
    <div class="lines" style="gap:26px">
      <div>
        <h2>No <em>absent-target</em> option</h2>
        <p>Referential training pairs every prompt with a present object mask.</p>
      </div>
      <div class="after1">
        <h2>Probabilities <em>sum to one</em></h2>
        <p>Spatial softmax must place probability mass on image patches even when the target is absent.</p>
      </div>
      <div class="after2">
        <h2>One scalar gate for <em>all tokens</em></h2>
        <p>Cross-attention directly perturbs both the <b>[CLS]</b> token and background patches.</p>
      </div>
    </div>
  </div>
</template>
