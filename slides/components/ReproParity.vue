<script setup>
const scale = 5.35
const rows = [
  { label: 'Unsteered DINOv2', sub: 'No text prompt', score: 43.81, text: '43.81%', color: '#7b8a92', step: '' },
  { label: 'Original paper', sub: 'Ruthardt et al.', score: 96.0, text: '96.0%', color: '#8f9ea5', step: 'after1' },
  { label: 'Official weights', sub: '2,305 / 2,390 hits', score: 96.44, text: '96.44%', color: '#394c56', step: 'after1' },
  { label: 'Our 125k reproduction', sub: '2,296 / 2,390 hits', score: 96.07, text: '96.07%', color: 'var(--green)', step: 'after2', key: true },
]
</script>

<template>
  <svg
    viewBox="0 0 1012 284"
    style="margin-top:24px"
    role="img"
    aria-label="Global CORE Precision@1 across 2,390 queries: Unsteered DINOv2 43.81%, paper 96.0%, official weights 96.44%, our reproduction 96.07%."
  >
    <path d="M312 12v256" stroke="#d1d9d8" stroke-width="1.8" />

    <g class="after1">
      <path :d="`M${312 + 96.0 * scale} 14v252`" stroke="var(--green)" stroke-width="1.6" stroke-dasharray="5 5" opacity="0.55" />
    </g>

    <g
      v-for="(row, index) in rows"
      :key="row.label"
      :class="row.step"
      :transform="`translate(0 ${index * 66 + 34})`"
    >
      <text x="0" y="-1" :class="row.key ? 'key' : 'heavy'" style="font-size:24px">{{ row.label }}</text>
      <text x="0" y="29" class="label">{{ row.sub }}</text>

      <rect
        x="312"
        y="-16"
        :width="row.score * scale"
        height="28"
        rx="3"
        :fill="row.color"
      />

      <text
        :x="328 + row.score * scale"
        y="7"
        :class="row.key ? 'key' : 'heavy'"
        :style="{ fontSize: row.key ? '29px' : '25px' }"
      >
        {{ row.text }}
      </text>
    </g>

    <g class="after2">
      <path
        :d="`M${312 + 43.81 * scale + 8} 258H${312 + 96.07 * scale - 8}`"
        stroke="var(--green)"
        stroke-width="2"
      />
      <text
        :x="312 + (43.81 + 96.07) * 0.5 * scale"
        y="279"
        text-anchor="middle"
        class="key"
        style="font-size:19px"
      >
        +52.26 percentage points
      </text>
    </g>
  </svg>
</template>
