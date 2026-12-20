<script setup>
const items = [
  {
    photo: '/photos/kitchen-22.jpg',
    alt: 'Illustrative CORE kitchen scene without olive oil representing absent-target rejection',
    skill: 'No-target rejection',
    gain: '+19.3',
    detail: 'gRefCOCO · 38.0% → 57.3%',
    step: '',
  },
  {
    photo: '/photos/mosaic-bus.png',
    alt: 'Illustrative four-scene collage with steered attention focused on the bus',
    skill: 'Attention steering',
    gain: '+15.1',
    detail: 'MOSAIC AP · 62.9% → 78.0%',
    step: 'after1',
  },
  {
    photo: '/photos/bird.jpg',
    alt: 'Illustrative Waterbirds image of a waterbird placed against land foliage',
    skill: 'Group robustness',
    gain: '+9.7',
    detail: 'Waterbirds · 74.1% → 83.8%',
    step: 'after2',
  },
]
</script>

<template>
  <div class="ground-results">
    <section v-for="item in items" :key="item.skill" :class="item.step">
      <img :src="item.photo" :alt="item.alt" />
      <h2>{{ item.skill }}</h2>
      <p class="gain">{{ item.gain }}</p>
      <p class="detail">{{ item.detail }}</p>
    </section>
  </div>
</template>

<style scoped>
.ground-results {
  display: grid;
  grid-template-columns: repeat(3, 274px);
  justify-content: space-between;
  margin-top: 16px;
}
.ground-results img {
  display: block;
  width: 274px;
  height: 232px;
  object-fit: cover;
}
.ground-results h2 {
  margin-top: 14px;
  font-size: 24px;
  font-weight: 680;
  line-height: 1.24;
  letter-spacing: -0.015em;
}
.ground-results .gain {
  margin-top: 5px;
  font-size: 52px;
  font-weight: 700;
  line-height: 1.06;
  letter-spacing: -0.045em;
  color: var(--green);
}
.ground-results .detail {
  margin-top: 5px;
  font-size: 20px;
  line-height: 1.25;
  color: var(--soft);
}
</style>
