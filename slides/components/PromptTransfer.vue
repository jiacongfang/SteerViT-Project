<script setup>
const rows = [
  {
    step: '',
    compact: false,
    parts: [{ text: '“the mug”' }],
    matches: '1 / 3',
    allMatch: false,
    hits: [
      { src: '/photos/mug-p1-1.png', match: false, alt: 'Black ceramic mug on turntable stand' },
      { src: '/photos/mug-p1-2.png', match: true, alt: 'Target white speckled enamel mug with black rim' },
      { src: '/photos/mug-p1-3.png', match: false, alt: 'Blue and white floral porcelain mug' },
    ],
  },
  {
    step: 'after1',
    compact: false,
    parts: [
      { text: '“the ' },
      { text: 'white', key: true },
      { text: ' mug”' },
    ],
    matches: '1 / 3',
    allMatch: false,
    hits: [
      { src: '/photos/mug-p2-1.png', match: true, alt: 'Target white speckled enamel mug ranked first' },
      { src: '/photos/mug-p2-2.png', match: false, alt: 'White mug with blue leaf pattern' },
      { src: '/photos/mug-p2-3.png', match: false, alt: 'Tall plain white cup' },
    ],
  },
  {
    step: 'after2',
    compact: true,
    parts: [
      { text: '“the white ' },
      { text: 'enamel', key: true },
      { text: ' mug with ' },
      { text: 'black dots', key: true },
      { text: ' and a ' },
      { text: 'black rim', key: true },
      { text: '”' },
    ],
    matches: '3 / 3',
    allMatch: true,
    hits: [
      { src: '/photos/mug-p3-1.png', match: true, alt: 'Target white speckled enamel mug, angled view' },
      { src: '/photos/mug-p3-2.png', match: true, alt: 'Target white speckled enamel mug, front logo view' },
      { src: '/photos/mug-p3-3.png', match: true, alt: 'Target white speckled enamel mug, handle view' },
    ],
  },
]
</script>

<template>
  <div class="pt">
    <div class="pt-query">
      <p class="pt-col-head">Query image</p>
      <img
        src="/photos/mug-query.png"
        alt="Query photo of a white speckled enamel mug with black dots and a black rim"
        class="pt-query-img"
      />
      <p class="pt-query-note">Same frozen encoder.<br />Only the prompt changes.</p>
      <div class="pt-legend">
        <span><i class="swatch is-match" />Same mug</span>
        <span><i class="swatch is-miss" />Different mug</span>
      </div>
    </div>

    <div class="pt-table">
      <div class="pt-grid pt-head">
        <span>Prompt</span>
        <span class="center">Rank 1</span>
        <span class="center">Rank 2</span>
        <span class="center">Rank 3</span>
        <span class="right">Match</span>
      </div>

      <div
        v-for="(row, rIdx) in rows"
        :key="rIdx"
        class="pt-grid pt-row"
        :class="row.step"
      >
        <p class="pt-prompt" :class="{ compact: row.compact }">
          <template v-for="(part, pIdx) in row.parts" :key="pIdx">
            <strong v-if="part.key">{{ part.text }}</strong>
            <template v-else>{{ part.text }}</template>
          </template>
        </p>
        <img
          v-for="(hit, hIdx) in row.hits"
          :key="hIdx"
          :src="hit.src"
          :alt="hit.alt"
          class="pt-thumb"
          :class="hit.match ? 'is-match' : 'is-miss'"
        />
        <span class="pt-score" :class="{ all: row.allMatch }">{{ row.matches }}</span>
      </div>
    </div>
  </div>
</template>

<style scoped>
.pt {
  margin-top: 16px;
  display: grid;
  grid-template-columns: 236px 1fr;
  gap: 32px;
  align-items: start;
}

.pt-col-head,
.pt-head {
  font-size: 18px;
  line-height: 1.3;
  font-weight: 580;
  color: var(--soft);
  padding-bottom: 8px;
  border-bottom: 1.5px solid var(--rule);
}

.pt-col-head {
  margin-bottom: 10px;
}

.pt-query-img {
  display: block;
  width: 236px;
  height: 175px;
  object-fit: cover;
  border: 2.5px solid var(--ink);
}

.pt-query-note {
  margin-top: 16px;
  font-size: 19px;
  letter-spacing: -.015em;
  line-height: 1.38;
  color: var(--soft);
}

.pt-legend {
  margin-top: 22px;
  display: flex;
  flex-direction: column;
  gap: 8px;
  font-size: 18px;
  line-height: 1.3;
  color: var(--ink);
}

.pt-legend span {
  display: flex;
  align-items: center;
  gap: 10px;
}

.swatch {
  display: inline-block;
  width: 18px;
  height: 12px;
  border: 3px solid transparent;
}

.swatch.is-match {
  border-color: var(--green);
}

.swatch.is-miss {
  border-color: var(--rust);
}

.pt-grid {
  display: grid;
  grid-template-columns: 208px repeat(3, 144px) 60px;
  column-gap: 11px;
  align-items: center;
}

.pt-head .center {
  text-align: center;
}

.pt-head .right {
  text-align: right;
}

.pt-row {
  padding: 10px 0;
}

.pt-row + .pt-row {
  border-top: 1.5px solid var(--rule);
}

.pt-prompt {
  font-size: 22px;
  line-height: 1.28;
  font-weight: 540;
  color: var(--ink);
  padding-right: 4px;
}

.pt-prompt.compact {
  font-size: 19.5px;
  line-height: 1.26;
}

.pt-thumb {
  display: block;
  width: 144px;
  height: 104px;
  object-fit: cover;
}

.pt-thumb.is-match {
  border: 3.5px solid var(--green);
}

.pt-thumb.is-miss {
  border: 3px solid var(--rust);
}

.pt-score {
  text-align: right;
  font-size: 24px;
  font-weight: 600;
  color: var(--soft);
  white-space: nowrap;
}

.pt-score.all {
  font-size: 26px;
  font-weight: 700;
  color: var(--green);
}
</style>
