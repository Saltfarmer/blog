# SEO for Saltfarmer Blog

Search visibility through clarity and correctness, not gimmicks. Everything here is tied to how *this* blog is built: Jekyll + Minimal Mistakes on GitHub Pages, URL `https://saltfarmer.github.io/blog/<category>/<slug>/`, sitemap and RSS generated automatically, meta description taken from `description:` → `excerpt:` in that order.

Principle: **the reader first, Google second, and never at the cost of the voice.** A post that sounds like Candra and answers one question well beats a stuffed one.

## 1. Pick one search intent per post

1. Write the question a real person would type: "vlookup vs xlookup", "sql window functions example", "dota 2 patch 7.42 changes", "how to read books again".
2. Choose **one main keyword** (2–5 words) and **2–3 variants** (synonyms, longer forms).
3. Check the blog for a post that already targets it. If one exists, **update that post** (add `last_modified_at`) or link to it; don't write a near-duplicate that competes with it.
4. Journals are exempt: they rank for nothing and that's fine. Give them an honest title and stop.

## 2. Where the keyword goes (naturally, once each)

| Place | Rule |
|---|---|
| `title` | Main keyword in the **first half**. 50–60 characters ideal, 70 max (Google cuts the rest). Formula: `Primary Topic: Specific Modifier` → "VLOOKUP vs XLOOKUP: Join Excel Tables Without Forgetting" |
| Filename / slug | 3–6 words, lowercase, hyphens, keyword first: `2026-12-02-vlookup-vs-xlookup-excel.md`. No dates or stop-words padding |
| `excerpt` (meta description) | 120–160 characters. Formula: *action + topic + value + one concrete detail*. Honest, keyword once, no profanity |
| First 100 words | Keyword or a close variant appears in the hook |
| One `##` heading | A variant, phrased as people search ("## 3. When to Use XLOOKUP Instead of VLOOKUP") |
| Image alt text | Describe the image; include the keyword only if it truly describes it |
| `tags` | 3–5 lowercase variants and related topics |

Never repeat the keyword more than the sentence needs. If reading it aloud sounds weird, cut it.

## 3. Headings

- The theme prints the title as the only H1. The body starts at `##`. Never write `# …` in the body.
- `##` and `###` follow the real hierarchy, numbered (`## 1.`, `### A.`). Don't skip levels for looks.
- Questions as headings work well for explainers ("## 2. Why Does My JOIN Duplicate Rows?").

## 4. Snippet-friendly writing

- `takeaways` (3–5 full sentences) render as the Key takeaways box: a ready-made answer block.
- Answer the main question in **one plain paragraph (40–60 words)** early in the post, then go deeper.
- Use lists for steps and tables for comparisons; Google lifts both.
- `## Quick Reference` tables in tutorials are good snippet bait.

## 5. Links

- **Internal:** 2–3 links to older posts with descriptive anchors ("my post on [SQL joins](…)"), never "click here". Link new tutorials from the previous series part, and add a link back from 1–2 strong older posts after publishing.
- **External:** link the original source for every fact, quote and number. It builds trust and is the honest thing to do anyway.
- Series parts link previous and next.

## 6. Images and speed

- Self-hosted WebP in `/assets/images/<slug>/`, under ~150 KB each; teaser 1200×630.
- Body: `![Descriptive alt text]({{ site.baseurl }}/assets/images/<slug>/<file>.webp)`. A bare `/assets/…` path breaks on this site.
- No hotlinks (Google thumbnails, Pinterest, Twitter, Medium): they break or get blocked and slow the page.
- Every post needs `header.teaser`; it is also the share image (`og:image`).

## 7. Freshness

- When you update an old post substantially, add `last_modified_at: YYYY-MM-DD` to the front matter and fix outdated versions/prices.
- Dated topics (patches, model releases) carry the version and date in the title or first line.

## 8. Structured data (current gap)

The blog's `seo.html` outputs meta, Open Graph and Twitter tags, but **no JSON-LD**. A `BlogPosting` block would help rich results. It is a one-time theme change, not something to paste into each post:

```html
<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "BlogPosting",
  "headline": {{ page.title | jsonify }},
  "description": {{ page.excerpt | strip_html | strip | jsonify }},
  "image": {{ page.header.teaser | absolute_url | jsonify }},
  "datePublished": "{{ page.date | date_to_xmlschema }}",
  "dateModified": "{{ page.last_modified_at | default: page.date | date_to_xmlschema }}",
  "author": { "@type": "Person", "name": "Gama Candra Tri Kartika", "url": "https://saltfarmer.github.io/" },
  "publisher": { "@type": "Person", "name": "Saltfarmer" },
  "mainEntityOfPage": {{ page.url | absolute_url | jsonify }}
}
</script>
```

Only add `FAQPage` schema when the post really has a Q&A section.

## 9. Anti-patterns

| Anti-pattern | Fix |
|---|---|
| Keyword stuffing, "best X 2026 ultimate guide" titles | Write the title a friend would click |
| 130-character titles with three em dashes | Main topic + one modifier; move the rest to the excerpt |
| Two posts chasing the same keyword | Update and link the older one |
| Excerpt that repeats the title | Add the value and one concrete detail |
| Generic anchors ("here", "this post") | Name what's behind the link |
| Schema for content that isn't there | Match schema to the page |
| SEO edits that flatten the voice | Keep the greeting, asides and sign-off |

## 10. SEO review output (when asked to audit a post)

```text
[HIGH] Title is 141 characters
Location: _posts/2026-12-01-intermediate-sql-6-….md (title)
Issue: Google shows ~60 characters; the main topic "window functions" is buried.
Fix: "Intermediate SQL 6 : Subqueries and Window Functions" (52 chars); move the rest to the excerpt.
```

Severity: HIGH (blocks indexing or clicks), MEDIUM (weakens ranking), LOW (polish). Every finding names the file and field.
