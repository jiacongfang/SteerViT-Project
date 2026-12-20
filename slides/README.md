# Steerable Visual Representations

Open `SteerViT.html` in a desktop browser to present offline. Use the right and left arrow keys to advance or revisit a build. Press `F` for full screen. Select **Presenter Mode** in the Slidev toolbar to see the speaker notes. `SteerViT.pdf` shows the final state of each slide.

In Presenter Mode, select **EN**, **中文** or **双语** in the Notes controls, or press `L` to cycle through the three views. Switching languages keeps the current slide and animation step. The audience sees the English slides throughout.

## Running order

| Slides | Start | Topic |
| --- | --- | --- |
| 1–7 | 00:00 | Original paper, model comparison and patch-level training |
| 8–12 | 05:45 | Reproducing attention and retrieval |
| 13–18 | 09:25 | Open-world grounding |
| 19–26 | 14:05 | Steer-RAE, from localization to editing |
| 27 | 19:15 | Closing and project links |

The planned durations in the English speaker notes add up to 20 minutes. Each `[Click]` cue advances one build. Slide 11 compares global retrieval results. Slide 12 presents all six CORE scenes, training checkpoints and mask validation from Table 1.

## Editing

Use Node.js 22.22 or newer. From this directory, run `npm ci` and `npm run dev`. The deck entry is `slides.md`. The slide text and English speaker notes are in `pages/`, the Chinese notes in `notes/`, the animated diagrams in `components/`, and shared styling in `style.css`. Each Chinese note is keyed by its slide title and contains an opening paragraph followed by one entry per click.

Run `npm run html` for the self-contained talk, `npm run export` for the PDF or `npm run build` for a static site. To select an existing Chrome or Chromium installation, use `npm run export -- --executable-path /path/to/chromium`.

The deck bundles Linux Libertine Semibold for slide titles. Body text uses Avenir Next when installed and falls back to the bundled Source Sans 3. To match the presentation PDF, export on a machine with Avenir Next installed.

## Material and attribution

- The original work is [Steerable Visual Representations](https://arxiv.org/abs/2604.02327) by Ruthardt et al. The opening uses their teaser and poster. Slide 5 uses the unchanged [project page Figure 1](https://jonaruthardt.github.io/project/SteerViT/static/images/pareto_plot.png).
- The mug retrieval on slide 3 uses the original authors’ poster. The training example uses the SteerViT referring expression and mask for `COCO_train2014_000000137202`. The kitchen retrieval illustrates query `60653` from CORE. The matched kitchens are variants of `60753`. The bird example is a crop from Waterbirds.
- The [course project](https://github.com/jiacongfang/SteerViT-Project) results follow the corrected report at `2bf6c60`. Reproduction times come from the two training logs. Attention, reconstruction and editing examples are from report Figures 3, 4 and 7. The station sign details use identical crops of those outputs.
- The token grids illustrate the computation. The photographs on the local editing slides show actual source images and experimental results. Source details and evaluation caveats are in the speaker notes.
