# Front matter rules

## Full example

```yaml
---
title: "VLOOKUP vs XLOOKUP: Join Excel Tables Without Forgetting"
lang: en
excerpt: "A practical guide to Excel lookups for SQL and pandas people: VLOOKUP, INDEX MATCH and XLOOKUP with flowcharts and a free practice workbook."
takeaways:
  - "XLOOKUP replaces most VLOOKUP and INDEX MATCH cases and does not break when columns move."
  - "Exact match is the safe default; approximate match needs sorted data."
  - "Think of every lookup as a LEFT JOIN that returns only the first match."
header:
  teaser: /assets/images/vlookup-vs-xlookup-excel/teaser.webp
comments: true
share: true
categories:
  - Data Analytics
tags:
  - excel
  - xlookup
  - vlookup
  - data analysis
---
```

Optional keys: `series` + `series_order`, `colab`, `notebook`, `dataset` (fill the "Run it yourself" box), `featured: true` (only the 3–6 best posts on the blog), `last_modified_at: 2026-12-07` (after a real update), `description:` (overrides the excerpt in Google if you want a different meta text).

## YAML must be valid

If the YAML breaks, Jekyll silently drops the title, date and teaser and the post shows up **blank at the top of the home page**. Rules:

- `key: value` with exactly one space **after** the colon and none before: `teaser: /assets/…`. Never `teaser : …` or `image:https://…`.
- Quote any value that contains `:`, `#`, `'` or starts with a special character: `title: "Dota 2 Patch 7.42 : Item Potency"`.
- Two-space indentation for nested keys (`header:` → `  teaser:`); no tabs.
- Lists use `  - item`.

## Field rules

| Field | Rule |
|---|---|
| Filename | `_posts/YYYY-MM-DD-keyword-first-slug.md`; lowercase, hyphens, no spaces, no "copy" |
| `title` | Title Case, 50–60 chars ideal, ≤ 70. Series: `"<Series> <N> : <Topic>"` (spaces around the colon, as in existing posts). No ALL CAPS |
| `lang` | `en` or `id` |
| `excerpt` | Always. 120–160 chars, honest, keyword once, no profanity |
| `takeaways` | 3–5 full sentences (Key takeaways box) |
| `categories` | Exactly **one**, from the list below |
| `tags` | 3–5, lowercase |
| `header.teaser` | Required. Self-hosted WebP 1200×630 in `/assets/images/<slug>/`. No `header.image` unless you want a big banner on the post |
| `comments` / `share` | `true` on every post |

## Categories in use (Dec 2026)

Journal (27) · Pandas (14) · Self Improvement (12) · Classification (10) · Data Wrangling (10) · Tips (9) · Visualization (9) · Data Engineering (7) · Python (6) · Dota (6) · Scoring (5) · Clustering (4) · Regression (4) · Data Science Project (4) · Deep Learning (3) · Numpy (2) · Rust (2) · News (2) · Gaming (2) · TOEFL (2) · Forecasting (2) · Natural Language Processing (2) · AI (1) · AI Tools (1) · Data Analytics (1) · Unsupervised Learning (1) · Statistics (1) · Scraping (1)

Reuse an existing category before inventing a new one.

## Series: next part to write (as of 7 Dec 2026)

| Series | Category | Last part | Next `series_order` |
|---|---|---|---|
| Intermediate SQL | Data Engineering | 6 | 7 |
| Rust for Data Analysis | Rust | 2 | 3 |
| Rediscovering Reading | Self Improvement | 2 (both saved as `series_order: 1`; Part II should be 2) | 3 |
| Gaming Guides | Gaming | 1 | 2 |
| Data Science Fundamentals | Tips | 10 | 11 |
| Pandas Exercises | Pandas | 8 | 9 |
| Algorit.ma Bootcamp | Data Science Project | 8 | 9 |
| Data Preprocessing | Data Wrangling | 6 | 7 |
| Python Crash Course | Python | 6 | 7 |
| Python Data Visualization | Visualization | 5 | 6 |
| Python for Data Science | Python | 5 | 6 |
| Evaluation Metrics | Scoring | 4 | 5 |
| LeTAD (Dota 2) | Dota | 3 | 4 |
| Belajar Machine Learning (id) | Tips | 3 | 4 |
