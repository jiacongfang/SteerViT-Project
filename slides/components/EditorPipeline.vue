<script setup>
const cells = Array.from({ length: 16 * 16 }, (_, index) => {
  const column = index % 16
  const row = Math.floor(index / 16)
  const distance = Math.abs(column - 7.5)
  const bowl = row >= 4 && row <= 9 && distance < (row === 9 ? 2 : 3)
  const glass = bowl || (row > 9 && row <= 12 && distance < 1) || (row === 13 && distance < 3)
  const scene = row < 6 ? '#acd0e0' : row < 9 ? '#65b4b7' : '#e1cab1'
  return {
    column,
    row,
    gate: glass ? (distance > 2 || row === 4 ? '#80b6a3' : '#00835d') : '#dce5e4',
    edit: glass ? (bowl ? '#952949' : '#69849a') : scene,
  }
})
</script>

<template>
  <svg class="pipeline" viewBox="0 0 1012 398" role="img" aria-label="An RAE encodes the image. Two stages share Qwen. The steerer predicts where to edit and the DiT proposes an edit. After sampling, the map blends the proposal with the original tokens, followed by one RAE decode.">
    <image href="/photos/drink.png" y="95" width="166" height="166"/>
    <text x="83" y="293" class="heavy">Source</text>
    <path d="M175 178H201m-8-7 8 7-8 7"/>
    <text x="255" y="170" class="heavy">RAE</text>
    <text x="255" y="201" class="label">encoder</text>
    <g class="after1">
      <path d="M301 178H316V55H352m-8-7 8 7-8 7"/>
      <text x="464" y="51" class="key">1 · Locate</text>
      <text x="464" y="80" class="label">Steer SigLIP 2</text>
      <g transform="translate(581 9)">
        <rect v-for="cell in cells" :key="cell.row*16+cell.column" :x="cell.column*5.9" :y="cell.row*5.9" width="5.45" height="5.45" :fill="cell.gate"/>
      </g>
      <text x="628" y="131" class="label">Soft map</text>
      <text x="464" y="170" class="heavy" style="font-size:22px">Shared Qwen2.5</text>
      <text x="464" y="201" class="label">Instruction</text>
      <path class="instruction" d="M464 143V97m-7 8 7-8 7 8"/>
    </g>
    <g class="after2">
      <path d="M316 178V296H352m-8-7 8 7-8 7"/>
      <path class="instruction" d="M366 80H345V108M345 245V277H366m-7-6 7 6-7 6"/>
      <text transform="translate(352 176) rotate(-90)" class="label" style="fill:var(--green)">Feature shift</text>
      <path class="instruction" d="M464 214V252m-7-8 7 8 7-8"/>
      <text x="464" y="286" class="key">2 · Generate</text>
      <text x="464" y="315" class="label">In-context DiT</text>
      <g transform="translate(581 245)">
        <rect v-for="cell in cells" :key="cell.row*16+cell.column" :x="cell.column*5.9" :y="cell.row*5.9" width="5.45" height="5.45" :fill="cell.edit"/>
      </g>
      <text x="628" y="229" class="label">Proposed edit</text>
    </g>
    <g class="after3">
      <path class="instruction" d="M686 55H739V145m-7-8 7 8 7-8"/>
      <path d="M686 293H735V206m-7 8 7-8 7 8"/>
      <path d="M255 218V375H769V206" stroke-dasharray="6 4"/>
      <path d="M762 214l7-8 7 8"/>
      <text x="494" y="367" class="label">Original tokens</text>
      <text x="750" y="183" class="key">Blend</text>
      <path d="M794 176H836m-8-7 8 7-8 7"/>
      <image href="/photos/drink-norm.png" x="846" y="95" width="166" height="166"/>
      <text x="929" y="293" class="heavy">Output</text>
      <text x="929" y="321" class="label">RAE decoder</text>
    </g>
  </svg>
</template>

<style scoped>
.pipeline { width: 100%; margin-top: 11px; }
.pipeline text { text-anchor: middle; }
.pipeline path { stroke: #647782; fill: none; stroke-width: 2.6; stroke-linejoin: round; }
.pipeline path.instruction { stroke: var(--green); }
</style>
