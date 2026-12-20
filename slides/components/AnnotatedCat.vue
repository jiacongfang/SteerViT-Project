<template>
  <div class="hero-image">
    <img src="/photos/cat.jpg" alt="A cat on a desk beside a TV remote and a bookshelf"/>
    <svg viewBox="0 0 336 336" class="annotations" role="img" aria-label="Three candidate targets, a cat, books and a remote control">
      <g fill="none" stroke="white" stroke-width="2.3" stroke-linejoin="round">
        <path d="M91 82V69h14M192 69h14v13M91 158v14h14M192 172h14v-14"/>
        <path d="M249 23V9h14M316 9h13v14M249 195v14h14M316 209h13v-14"/>
      </g>
      <text x="91" y="59">cat</text>
      <text x="329" y="231" text-anchor="end">books</text>
      <path class="remote-box" transform="rotate(-12 72 254)" fill="none" stroke-linecap="round" d="M17 251v-13h16M116 238h15v13M17 264v13h16M116 277h15v-13"/>
      <text class="remote-label" x="15" y="216">remote control</text>
    </svg>
  </div>
</template>
