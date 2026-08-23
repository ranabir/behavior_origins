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

---

## 2026-08-23 (later) — restyled toward the LessWrong reading experience

**Request:** make the page read more like a LessWrong post.

**Method.** The previous styling was written from a general impression of the LessWrong reading
experience. This pass measured the real thing instead: `lesswrong.com` returns 403 to `curl`, so a
post page was rendered in headless Chrome and the values were sampled from the pixels.

| Property | Measured on a rendered LW post | Adopted here |
|---|---|---|
| Text column width | ~686 px at a 1440 px viewport | `--measure: 682px` |
| Body text colour | `#201f1e` | `--ink: #201f1e` |
| Byline grey | `#787878` | `--ink-faint: #787878` |
| Body link colour | green, no underline | `--link: #5f9b65`, underline on hover only |
| Background | warm near-white | `--bg: #fefefc` |
| Body font | Warnock Pro (proprietary), falling back to Palatino | Palatino → Book Antiqua → Georgia stack |
| Body size / leading | ~20 px, ~1.5 | 20 px / 1.55 |
| Title | large serif, medium weight, tight leading, left-aligned | 3rem / 1.13 / 500 |
| Contents | sticky rail of tick-marked links in the left margin | reproduced with `position: sticky` |
| Byline format | `by Author · date · forum` in small grey sans | `Precursor project · date · read time · field` |
| Opening note | italic "Post Status:" paragraph before the body | `.poststatus` |

**On not copying anything.** No LessWrong asset, logo, wordmark, colour token file or font file was
downloaded or embedded. Warnock Pro is proprietary and is *not* shipped: the CSS names it in a font
stack and falls through to fonts the reader already has, which is what LessWrong itself does. What
was taken is layout and typographic proportion, measured from a screenshot.

**Structural changes to `index.html`**
- Every `<h2>` gained a stable `id`; body wrapped in `<article class="post">`.
- A `<nav class="toc">` was added with ten anchors. **It uses `position: sticky` and no
  JavaScript** — the page still has zero `<script>` tags. Active-section highlighting was
  considered and rejected because it would have required JS.
- The masthead was reordered to the LW sequence: kicker → title → byline metadata → standfirst,
  with the provenance paragraph moved out of the byline into an italic post-status note.

### Validation (re-run in full)

| # | Check | Result |
|---|---|---|
| 1 | All images resolve | **10/10**, 0 missing |
| 2 | All images have `alt` | pass |
| 3 | ToC anchors resolve | **10/10** map to an existing `<h2 id>` |
| 4 | JavaScript | **0 `<script>` tags** |
| 5 | No horizontal page overflow | measured in-page at **320 / 390 / 414 / 768 / 1024 / 1080 / 1280 / 1440 / 1920 px** — `scrollWidth == clientWidth` at every width |
| 6 | ToC breakpoint behaves | hidden ≤1080 px, shown ≥1280 px |
| 7 | Light and dark rendering | both checked; light forced via `--blink-settings=preferredColorScheme=1` |
| 8 | Narrow reading view | checked at a true 390 px viewport (iframe inside a wider window, per the note above) |
| 9 | Precursor numbers unchanged | `00_validate_precursor_results.py` still **75/75** |

**Defect found and fixed:** the two-digit section number "10" collided with its label in the
contents rail (`min-width: 1.15em` was sized for one digit). Fixed with `min-width: 1.6em` plus
tabular numerals.

**Known and accepted:** at 320 px the widest table exceeds its container and scrolls inside its own
`.tablewrap` (`overflow-x: auto`). The page itself does not scroll horizontally. This is the
intended containment, not a defect.
