<script setup>
const stages = ['Source latent', 'Target region', 'Proposed edit', 'Blended latent']
const tokens = Array.from({ length: 256 }, (_, index) => {
  const column = index % 16
  const row = Math.floor(index / 16)
  const distance = Math.abs(column - 7.5)
  const bowl = row >= 4 && row <= 9 && distance <= (row === 9 ? 1.5 : 2.5)
  const stem = row >= 10 && row <= 12 && distance < 1
  const base = row === 13 && distance < 3
  const glass = bowl || stem || base
  const edge = bowl && (distance === 2.5 || row === 4)
  const sky = ['#6caccb', '#81bbd7', '#9ccde0', '#b1d9e6', '#c4e4ef', '#c4e4ef']
  const beach = sky[row] ?? (row <= 8 ? '#48a6a8' : '#e0caae')
  const tint = row < 6 ? '#ead0b6' : row <= 8 ? '#9caeb2' : '#cdbba7'
  const source = glass ? (bowl ? '#f37d4c' : '#758796') : beach
  const proposal = glass ? (bowl ? '#831f49' : '#637888') : tint
  const gate = glass ? (edge ? '#68b799' : '#00734e') : '#e6ebeb'
  const blended = glass ? (edge ? '#ac3f4a' : proposal) : beach
  return { column, row, fills: [source, gate, proposal, blended] }
})
</script>

<template>
  <svg viewBox="0 0 1012 326" style="margin-top:24px" role="img" aria-label="Schematic latent grids. The steerer locates a glass. The DiT proposes wine and a tinted sky. After sampling, the soft map blends the proposal with the source tokens, retaining the blue sky.">
    <g v-for="(stage, index) in stages" :key="stage" :transform="`translate(${11 + 266 * index} 0)`">
      <g :class="index ? `after${index}` : ''">
        <text x="95" y="29" text-anchor="middle" :class="index === 3 ? 'key' : 'heavy'">{{ stage }}</text>
        <path v-if="index" d="M-57 148h39l-10-9m10 9-10 9" fill="none" stroke="#52616b" stroke-width="3"/>
        <rect v-for="token in tokens" :key="token.row * 16 + token.column"
          :x="token.column * 12" :y="53 + token.row * 12" width="10.8" height="10.8" rx="1.3"
          :fill="token.fills[index]"/>
      </g>
    </g>
    <g text-anchor="middle">
      <text class="label" x="106" y="281">16 × 16 tokens</text>
      <text class="label after1" x="372" y="281">Soft target map</text>
      <text class="label after2" x="638" y="281">DiT sample</text>
      <text class="label after3" x="904" y="281">Ready to decode</text>
    </g>
    <path class="after3" d="M372 291v7q0 13 13 13h506q13 0 13-13v-7l-8 9m8-9 8 9" stroke="#00734e" stroke-width="3" fill="none"/>
  </svg>
</template>
