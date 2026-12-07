# Visual style: teasers, charts, slides

## Colours

| Role | Name | Hex |
|---|---|---|
| Primary | Nusantara Blue | `#0857C3` |
| Secondary | Cakrawala Blue | `#307FE2` |
| Light accent | Mentari Blue | `#71C5E8` |
| Dark background | Deep Navy | `#042A61` |
| Light tint | Soft Ice | `#D6EFFB` |
| The one warm accent | Amber | `#C37408` (soft: `#E8A271`) |
| Decline / growth (charts only) | Coral Red / Emerald | `#C32A08` / `#08C316` |

- One warm accent per visual, on the single most important thing.
- Chart series in order Nusantara → Cakrawala → Mentari, then greys.
- Text contrast ≥ 4.5:1; white on Deep Navy or Nusantara, Deep Navy on Soft Ice.

## Fonts: one formal, one handwritten

| Use | Font | Notes |
|---|---|---|
| **Formal**: titles, body, labels, charts | **Inter** (fallbacks Aptos, Montserrat) | ExtraBold/Bold for titles, Regular/Medium for text. Free (OFL), on Google Fonts |
| **Handwritten**: a personal touch | **Pacifico** | Bold, rounded, looping script: the closest free font to the *gc3k* signature. Free (OFL), on Google Fonts |
| Handwritten, lighter alternative | Caveat Brush | For small notes and arrows on screenshots |

Rules for the handwritten font:
- **One accent per visual**: a single word or short phrase ("Part 7", "my take", "tonight's notes", the category label), a sticky-note annotation, or an arrow label on a screenshot.
- Never for body text, numbers in charts, or anything longer than ~4 words.
- Keep it in Amber, Mentari or white, slightly rotated (−4° to −8°) to look hand-placed.

## Signature

`assets/gc3k-signature.svg` is the vector *gc3k* signature (single colour via `currentColor`). Put it bottom-right on teasers and title slides, about 10–14% of the width, white on dark or Deep Navy on light, around 85% opacity. It is a mark, not a logo: don't stretch, outline or recolour it with gradients.

## Teaser images (1200×630)

Open `assets/teaser-maker.html` in any browser (double-click), type the title, category and optional handwritten note, pick a theme, and download the PNG. Convert to WebP if you like and save as `/assets/images/<slug>/teaser.webp`.

The look:
- Deep Navy → Nusantara Blue gradient with a faint Mentari dot grid (dark theme), or Soft Ice background (light theme)
- Amber accent bar + category label in Inter Bold uppercase
- Title in Inter ExtraBold, white, up to 3 lines
- Optional handwritten note in Pacifico (Amber), slightly rotated
- gc3k signature bottom-right, "Saltfarmer's Blog" bottom-left

## Charts and slides

- Inter everywhere; one message per chart, stated in the chart title ("Window functions cut the query from 9 s to 0.4 s").
- Remove chart junk: no 3D, no heavy gridlines, label lines directly instead of legends when possible.
- Slides: title slide in the teaser look; content slides on Soft Ice or white with Deep Navy text; signature on the title slide only.
