import { definePreparserSetup } from '@slidev/types'
import original from '../notes/original.zh.json'
import vision from '../notes/vision.zh.json'
import editor from '../notes/editor.zh.json'

const chinese: Record<string, string[]> = { ...original, ...vision, ...editor }

function paragraph(language: string, text: string) {
  const content = text.trim().replace(/\n\s*\n/g, '<br><br>')
  return `<span class="talk-script" lang="${language}">${content}</span>`
}

export default definePreparserSetup(() => [{
  name: 'bilingual-presenter-notes',
  async transformNote(note, { title, clicks }) {
    if (!note || !chinese[title])
      return

    const [script, source] = note.trim().split(/\n\nSource — /)
    const [duration, ...lines] = script.split('\n')
    const steps = lines.join('\n').split(/\[click\]/i)
    if (steps.length !== chinese[title].length || steps.length !== Number(clicks ?? 0) + 1)
      throw new Error(`Check the English and Chinese click cues for "${title}"`)

    const bilingual = steps.map((english, index) =>
      paragraph('en', english) + paragraph('zh-CN', chinese[title][index]),
    )
    const credit = source ? `\n\n<details class="talk-source"><summary>Source · 来源</summary>${source}</details>` : ''
    return `${duration}\n\n${bilingual.join('\n\n[Click] ')}${credit}`
  },
}])
