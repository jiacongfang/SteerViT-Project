<template>
  <div class="repro-market">
    <figure>
      <img src="/photos/market.png" alt="Cluttered outdoor market stall with grey and rainbow umbrellas" />
      <figcaption>Market scene</figcaption>
    </figure>

    <figure class="after1">
      <img src="/photos/market-dino.png" alt="Unsteered DINOv2 attention fixated on foreground table snacks" />
      <figcaption><em>DINOv2 · fixed</em></figcaption>
    </figure>

    <svg class="divider after2" viewBox="0 0 18 188" aria-hidden="true">
      <path d="M9 14v160" stroke="#d1d9d8" stroke-width="1.8" />
      <path d="M5 86l6 8-6 8" fill="none" stroke="#00734e" stroke-width="2.5" />
    </svg>

    <figure class="after2">
      <img src="/photos/grey.png" alt="Reproduced SteerViT attention focused on the grey umbrella on the left" />
      <figcaption><strong>“grey umbrella”</strong></figcaption>
    </figure>

    <figure class="after2">
      <img src="/photos/rainbow.png" alt="Reproduced SteerViT attention focused on the rainbow umbrella" />
      <figcaption><strong>“rainbow umbrella”</strong></figcaption>
    </figure>

    <figure class="after2">
      <img src="/photos/red.png" alt="Reproduced SteerViT attention focused on the person in red on the right" />
      <figcaption><strong>“man in red”</strong></figcaption>
    </figure>
  </div>
</template>

<style scoped>
.repro-market {
  display: grid;
  grid-template-columns: 1fr 1fr 18px 1fr 1fr 1fr;
  gap: 11px;
  align-items: start;
  margin-top: 34px;
}
.repro-market img {
  display: block;
  width: 100%;
  aspect-ratio: 1;
  object-fit: cover;
}
.repro-market figcaption {
  font-size: 19px;
  margin-top: 11px;
  line-height: 1.25;
  white-space: nowrap;
}
.repro-market figure:nth-last-of-type(2) { transition-delay: .25s; }
.repro-market figure:last-of-type { transition-delay: .5s; }
.repro-market .divider {
  width: 18px;
  height: 188px;
}
</style>
