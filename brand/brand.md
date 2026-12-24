# ModelLab brand (flagship showcase)

**EN:** Test real machine-learning models in your browser, then read the notebook that built them.
**FR:** Testez de vrais modèles de machine learning dans le navigateur, puis lisez le notebook.

## Logo
A lab flask holding a small network: two active nodes in orange, one open question in ink.

| file | use |
|---|---|
| `logo-light.svg` / `.png` | full logo on light backgrounds |
| `logo-dark.svg` / `.png` | full logo on dark backgrounds |
| `logo-mono.svg`, `mark-mono.svg` | one colour (`currentColor`) |
| `mark.svg`, `mark-dark.svg` | symbol alone, light and dark backgrounds |
| `favicon.svg`, `favicon-32.png`, `apple-touch-icon.png` | browser tab and home screen |
| `og.png` | social preview, 1200 x 630 |

Wordmarks are outlines, no font needed. Clear space: a quarter of the mark on every side. Minimum: logo 26 px high, icon 16 px. Full board: `brand-board.png`.

## Theme
Light (lab notebook) + dark (bench)

## Palette
### Light
| token | hex |
|---|---|
| --bg | `#F5F3EC` |
| --surf | `#FFFFFF` |
| --ink | `#1B1E24` |
| --muted | `#575B63` |
| --pri | `#1B1E24` |
| --acc | `#BE3E12` |
| --pos | `#2C7A3F` |
| --neg | `#C23A2B` |
| --hi | `#D7F75B` |

### Dark
| token | hex |
|---|---|
| --bg | `#111316` |
| --surf | `#1B1E23` |
| --ink | `#EEF0E8` |
| --muted | `#A0A49C` |
| --pri | `#D7F75B` |
| --acc | `#FF7A4D` |
| --pos | `#6BD08A` |
| --neg | `#FF6B5C` |
| --hi | `#D7F75B` |

## Type (Google Fonts)
- Display: **Bricolage Grotesque**  - Body/UI: **JetBrains Mono**
- `<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,800&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">`

## UI mood
Lab notebook meets instrument panel: graph-paper grid, chartreuse highlighter, model cards like specimen labels.

## Components
Model specimen cards with task tag, metric and Try button; drawing pad for CNN with live probability bars; notebook link chip on every model.

## Do / Don't
- Do: Show live predictions instantly; highlighter lime only behind ink text.
- Don't: No lime text on light bg, no robot/brain clip-art, no gradient blobs.
- All text pairs must meet WCAG AA (4.5:1 body, 3:1 large). Small sizes: favicon.svg (drawn for 16-32 px, follows the light/dark setting).
