<script setup>
import { useSlideContext } from '@slidev/client'

const { $clicks, $page, $frontmatter } = useSlideContext()
</script>

<template>
  <main class="oral" :data-step="$clicks">
    <header v-if="$frontmatter.part">
      <span>{{ $frontmatter.stage || $frontmatter.part }}</span>
      <span class="running-title">{{ $frontmatter.stage ? $frontmatter.part : '' }}<span>{{ String($page).padStart(2, '0') }}</span></span>
    </header>
    <slot />
  </main>
</template>
