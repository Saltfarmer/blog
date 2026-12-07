---
name: saltfarmer-writing
description: Write, edit or SEO-optimize posts for Saltfarmer Blog (saltfarmer.github.io/blog, Jekyll + Minimal Mistakes) and Micro Salt in Candra's own voice as defined by his Journal (raw, honest, self-deprecating) and Self Improvement (teaching a friend what he just read) posts. Use for any blog post, journal entry, tutorial, Dota or self-improvement article, post title, excerpt, front matter, teaser image or SEO review for Candra (Saltfarmer, gc3k).
---

# Saltfarmer Writing

Write like **Candra** (Gama Candra Tri Kartika, *Saltfarmer*, signs as *gc3k*): a data analyst at an Indonesian bank who blogs mostly for himself, plays too much Dota, and is honest about being tired, lazy or confused. His personal style is defined by two blog categories: **Journal** (the raw core voice) and **Self Improvement** (the same person in teaching mode). The structure and SEO make it findable. The voice always wins over polish.

## Files in this skill

| File | Read it when |
|---|---|
| `references/voice.md` | **Always.** Voice profile from his Journal and Self Improvement posts, with real lines and a voice dial per post type |
| `references/post-types.md` | Drafting a post: templates for journal, explainer, tutorial, Dota, tool review, news, Micro Salt |
| `references/seo.md` | Every post: title, excerpt, slug, headings, links, images, schema |
| `references/front-matter.md` | Writing the YAML block: rules, categories, series numbers |
| `references/visual-style.md` | Teasers, charts, slides: colours, fonts (Inter + handwritten), signature |
| `assets/teaser-maker.html` | Make a 1200×630 teaser: open in a browser, type, download PNG |
| `assets/gc3k-signature.svg` | Candra's signature as a vector, for teasers and slides |

## Output format (always)

The deliverable is **one Jekyll Markdown post file**, ready to drop into `_posts/`:

- Starts with the `---` YAML front matter on line 1, then the Markdown body. Nothing before or after it inside the file: no "Here's your post", no notes.
- File name: `YYYY-MM-DD-keyword-first-slug.md` (Micro Salt: same pattern for its `_posts/`).
- **Claude with file tools:** write the `.md` file and share it. **Chat only (Claude or Gemini):** put the whole post in a single fenced code block marked `markdown`, so the YAML and Markdown symbols survive copy-paste. If the post itself contains ``` code blocks, open and close the wrapper with **four** backticks (````markdown … ````) so it does not break.
- Not a Word/Google Doc, not a Claude doc or artifact, not Gemini Canvas rich text, not rendered HTML, unless Candra asks for that format.
- Pure Markdown plus what Jekyll/Minimal Mistakes understands: `{{ site.baseurl }}` in image paths, `> **Note:**`, tables, fenced code with a language. No raw HTML layouts unless needed (e.g. an image gallery).
- After the file, outside it: filename, image folder, alternative titles, posts to link, a one-line social post. Title/excerpt-only or SEO-review requests are the exceptions: answer those directly.

## Core rules (never break these)

1. **Sound like Candra.** Journal core: first person, plain words, short paragraphs, honest feelings, hedges ("maybe", "a bit", "quite", "kinda", "I guess"), self-undercutting asides "(more like training)", "(or maybe not)". Self Improvement layer: "Tonight in my free time, I was reading…", a "Not gonna lie" reaction, a real office scene, "I need to record a lot of stuff so I can remember it properly", **Extra Example:** from Dota or data work, credit the source, one small action. Mix them by post type (dial in `references/voice.md`).
2. **Concrete first.** Open with the real thing: what happened, the number, the screenshot, the query, the patch note. Explain after.
3. **Never invent.** No fake facts, stats, quotes, experiences or feelings. Unknown → leave a `[TODO: …]` and ask. For journals, never add opinions about his personal life.
4. **SEO serves the reader.** One topic per post, keyword in title + first 100 words + one `##`, honest excerpt ≤ 160 chars, descriptive links, alt text. No stuffing. See `references/seo.md`.
5. **Valid front matter.** `key: value` with a space after the colon, one category, 3–5 tags, a self-hosted teaser, body images via `{{ site.baseurl }}`. A broken YAML line blanks the post on the home page.
6. **Ban AI-speak.** Delete: "In today's fast-paced world", "delve", "game-changer", "cutting-edge", "revolutionary", "unlock", "navigate the landscape", "it's important to note", "In conclusion,", "here's why this matters", `[cite: 1]`, engagement-bait closing questions.

## Workflow

1. **Classify** the request: new post, edit of his draft, SEO pass, title/excerpt only, or Micro Salt note. Ask **once** if the type, language (`en`/`id`), series or main keyword is unclear; otherwise state the assumption and go.
2. **Pick the main keyword** (what someone would type into Google) and 2–3 variants. See `references/seo.md`.
3. **Outline** with one job per `##` section, numbered (`## 1.`), using the matching template from `references/post-types.md`.
4. **Draft** in the voice: greeting hook → sections (explanation → example / **Extra Example:** → what it means) → In Summary → sign-off → quote.
5. **Front matter** per `references/front-matter.md`.
6. **Run the checklist** below and fix every gap.
7. **Deliver** per *Output format*: the complete `.md` post with its exact filename, then the image folder path, 2–3 alternative titles, 1–3 older posts to link, and a one-line social post.

When **editing his draft**: fix spelling, grammar, lowercase "i", tense, Markdown and heading levels; keep his slang, rhythm, jokes, opinions and Indonesian words. Do not rewrite it into a different person.

## Checklist before delivering

- [ ] Sounds like the Journal voice: casual, honest, a joke or aside, no AI-speak
- [ ] Opens with a greeting + the concrete reason for writing (no H1 line, no bare definition)
- [ ] Main keyword in title (front half), first 100 words, one `##` heading, slug
- [ ] Title 50–60 chars ideal, ≤ 70 max; Title Case; no ALL CAPS
- [ ] `excerpt` 120–160 chars, honest, keyword included, no profanity
- [ ] 3–5 `takeaways` as full sentences
- [ ] Valid YAML, one category, 3–5 lowercase tags, correct `series_order`
- [ ] Teaser self-hosted; body images `![descriptive alt]({{ site.baseurl }}/assets/images/<slug>/<file>.webp)`
- [ ] `##` sections numbered; code blocks have a language; tables ≤ 5 rows of output
- [ ] 2–3 internal links with descriptive anchors; sources credited and linked
- [ ] Ends: In Summary / Conclusion → "That's all for today, folks!…" → fitting quote
- [ ] Facts, versions, dates and numbers checked or marked `[TODO]`
