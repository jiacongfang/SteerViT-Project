<script setup lang="ts">
import { useNav } from '@slidev/client'
import { useEventListener, useLocalStorage } from '@vueuse/core'
import { nextTick, watch } from 'vue'

const { isPresenter } = useNav()
const languages = [
  { value: 'en', label: 'EN' },
  { value: 'zh', label: '中文' },
  { value: 'both', label: '双语' },
]
const language = useLocalStorage('steervit-notes-language', 'en')

function selectLanguage(value: string, event: MouseEvent) {
  language.value = value
  if (event.detail)
    (event.currentTarget as HTMLButtonElement).blur()
}

useEventListener('keydown', (event: KeyboardEvent) => {
  if (!isPresenter.value || event.key.toLowerCase() !== 'l' || event.repeat || event.isComposing
    || event.metaKey || event.ctrlKey || event.altKey || event.shiftKey
    || (event.target as HTMLElement).closest('input, textarea, select, [contenteditable="true"]'))
    return
  event.preventDefault()
  const current = languages.findIndex(option => option.value === language.value)
  language.value = languages[(current + 1) % languages.length].value
})

watch(language, async () => {
  if (!isPresenter.value)
    return
  await nextTick()
  const panel = document.querySelector('.slidev-presenter .slidev-note')
  const marker = panel?.querySelector('.slidev-note-click-mark-active')
  if (marker)
    marker.scrollIntoView({ block: 'center' })
  else
    panel?.scrollTo({ top: 0 })
})
</script>

<template>
  <div v-if="isPresenter" class="talk-language" :data-language="language" role="group" aria-label="Speaker notes language" title="Switch speaker notes language (L)">
    <span>Notes</span>
    <button v-for="option in languages" :key="option.value" type="button"
      :aria-pressed="language === option.value" @click.stop="selectLanguage(option.value, $event)">
      {{ option.label }}
    </button>
  </div>
</template>

<style>
@font-face {
  font-family: 'Notes SC';
  src: url('@fontsource/noto-sans-sc/files/noto-sans-sc-chinese-simplified-400-normal.woff2') format('woff2');
  font-display: swap;
}
.talk-language {
  display: inline-flex;
  align-items: center;
  gap: 3px;
  margin-inline: 8px;
  font: 600 15px/1.5 'Source Sans 3', 'PingFang SC', 'Microsoft YaHei', 'Notes SC', sans-serif;
}
.talk-language span { margin-right: 5px; }
.talk-language button { padding: 3px 9px; border-radius: 5px; white-space: nowrap; }
.talk-language button:hover { background: #80808025; }
.talk-language button[aria-pressed="true"] { color: white; background: #215d82; }
.slidev-note .talk-script[lang="zh-CN"] {
  display: none;
  font-family: 'Source Sans 3', 'PingFang SC', 'Microsoft YaHei', 'Notes SC', sans-serif;
  line-height: 1.65;
}
.slidev-presenter:has(.talk-language[data-language="zh"]) .talk-script[lang="en"] { display: none; }
.slidev-presenter:has(.talk-language[data-language="zh"]) .talk-script[lang="zh-CN"] { display: inline; }
.slidev-presenter:has(.talk-language[data-language="both"]) .talk-script[lang="zh-CN"] {
  display: block;
  margin-block: .45em .9em;
}
.slidev-note .talk-source { font-size: .82em; }
.slidev-note .talk-source summary { cursor: pointer; }
</style>
