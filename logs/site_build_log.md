# Site build & validation log

Page: `site/index.html` + `site/styles.css` + `site/assets/` (10 PNGs).
Serve with `python -m http.server 8000` from the repo root → `http://localhost:8000/site/`.

---

## 2026-08-23 — initial build

**What was built.** A single linear essay replacing the precursor's tabbed report
(`docs/index.html`, 1.2 MB with 9 base64-inlined figures, plus `docs/PROJECT_STORY.html`). The
precursor's HTML generator `scripts/make_story.py` (46 KB) is not carried over; this page is written
directly.

**Deliberate departures from the precursor page**

| Precursor | Here | Why |
|---|---|---|
| Sticky tab bar, 6 `.tab-panel`s, tab-switching JS | one linear column | the brief: a linear essay, not a dashboard |
| 9 figures inlined as base64 (1.2 MB HTML) | 10 figure files in `site/assets/` | the page is editable, the figures are diffable, and the HTML is 35 KB |
| Google Fonts (Fraunces + Inter) over the network | system serif stack (Charter → Iowan → Palatino → Georgia) | no network dependency; the page renders identically offline |
| Cards, callouts, emoji headings, coloured chips | plain headings, one note style, one example style | restraint |
| 2 `<script>`/`<style>` blocks | **0 scripts**, 1 external stylesheet | minimal JavaScript, as specified — there is none |

**Numbers.** No figure or number on the page is hand-entered from prose. Every quantitative claim is
asserted against `results/precursor/tables/` by `scripts/00_validate_precursor_results.py`
(**75 checks, all passing**). Two claims failed on the first run and were corrected to match the
tables rather than the other way round:

- "Qwen has 10 layers with negative test Pearson" → the table says **8** of 24.
- "every layerwise margin-delta CI straddles zero" → true for Pythia (24/24), but for GPT-2 **2 of
  12 exclude zero**, and both point the *wrong* way (patching made it more sycophantic). The essay
  now says this.

**Figures.** Nine are the precursor's originals, copied unmodified. One is generated here —
`EXP-000_intervention_family_comparison.png` — because no precursor figure puts the intervention
families on shared axes. It is drawn from two frozen CSVs, and both its caption and an in-figure
footnote state that the families were measured at different layer bands and different N.

---

## Validation performed

Renderer: headless Google Chrome. Server: `python -m http.server 8931` from the repo root.

| # | Check | Method | Result |
|---|---|---|---|
| 1 | All images resolve | parse `<img src>` from the HTML, stat each path | **10/10 present**, 0 missing |
| 2 | All images have `alt` text | regex over every `<img>` | **pass** |
| 3 | Relative links resolve over HTTP | `curl` each asset | `/site/` 200 (34.6 KB), `styles.css` 200, all 10 PNGs 200 |
| 4 | Page is self-contained | the section-8 figure originally pointed at `../results/figures/`; the build script now also writes a copy into `site/assets/` and the page references that | **fixed** — nothing under `site/` reaches outside it |
| 5 | No horizontal overflow | in-page probe measuring `documentElement.scrollWidth` vs `clientWidth` and every element's `getBoundingClientRect().right`, at **320 / 390 / 414 / 768 / 1024 px** | **no overflow at any width; zero offending elements** |
| 6 | Equations do not overflow | visual check of both `.eq` blocks at 1440 px and 390 px | pass, after the fix below |
| 7 | Desktop reading view | full-page render at 1440 px | pass |
| 8 | Narrow reading view | full-page render at a true 390 px viewport (see note) | pass — text, figures, captions and both tables wrap inside the column |
| 9 | Tables at narrow width | visual check of the controls table and the subspace tables at 390 px | pass — headers wrap, no clipping, no scrollbar needed |
| 10 | Readable without interaction | the page has no scripts, no tabs, no disclosure widgets | pass by construction |
| 11 | Captions self-contained | read each `figcaption` in isolation | pass — each states what is plotted, how to read it, its N, and its source CSV |

### Two real defects found and fixed

1. **`.eq` blocks collapsed their line breaks.** The multi-line equations rendered as one run-on
   paragraph, because a `<div>` collapses whitespace. Fixed with `white-space: pre-wrap` on `.eq`.
   Verified by re-render.
2. **Long artifact filenames inside `<code>` were unbreakable tokens.** Fixed with
   `overflow-wrap: anywhere` on `code` and `overflow-wrap: break-word` on `body`. Verified by the
   multi-width probe in check 5.

### Note on the narrow-width screenshots

Headless Chrome clamps its window below roughly 400 px wide but still crops the screenshot to the
requested size, which makes a correctly-laid-out page *look* clipped at `--window-size=390`. The
first narrow screenshots showed exactly this and were misleading. The authoritative check is #5, an
in-page measurement at a true 390 px viewport: `scrollWidth == clientWidth == 390`, no overflowing
elements. The narrow screenshots were then retaken by rendering the page inside a 390 px-wide iframe
within a wider window, which reproduces a real phone layout. The temporary probe page was deleted
after use.

### Not checked

- Real mobile hardware / touch behaviour.
- Safari and Firefox (rendering verified in Chrome only). The page uses no modern-only CSS beyond
  `prefers-color-scheme` and `overflow-wrap`, both broadly supported.
- Print stylesheet — none written, and none required.
