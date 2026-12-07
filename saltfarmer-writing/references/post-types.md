# Post types and templates

Every post except Micro Salt follows this spine:

1. Front matter (see `front-matter.md`)
2. **Hook**, 1–3 short paragraphs: greeting + the concrete reason I'm writing (a news item, something at work, a book, a patch, a repo) + what the reader gets. Main keyword appears here.
3. **Numbered `##` sections** (`## 1. …`), `###` with letters (`### A.`) for sub-points.
4. Each section: explanation → example or **Extra Example:** analogy → what it means in practice (**Impact:** line or "In data science—and in life—…").
5. One visual near the top of a section (GIF, chart, screenshot, diagram).
6. `## In Summary` or `## Conclusion: <one action>`, plus **Actionable takeaway:** / **Your Challenge:**.
7. Credit line if based on someone else's work.
8. Sign-off + quote.

Target lengths: Journal 400–1,100 words · Explainer / self-improvement / news / review 1,000–2,000 · Tutorial / patch 1,400–3,000 · Micro Salt 1–5 sentences.

---

## A. Journal (the voice in its rawest form)

```markdown
Hello everyone, long time no see. <Why I'm writing now, honestly. Maybe a self-aware aside about readers.>

## <Event or topic 1>

<What happened, in order. Feelings stated plainly. Parenthetical aside.>

## <Event or topic 2>

## Random sharing (books / games / anime)

That's all for today, folks! See ya!

> "<Quote>"
>
> – <Author>
```

- One `##` per topic, roughly chronological. No forced lessons.
- An assistant only fixes typos, structure and title. It never adds opinions or feelings he didn't write.
- Under ~150 words → it is a Micro Salt note instead.
- SEO is light here: honest title, excerpt, tags. Don't keyword-stuff a diary.

## B. Explainer / self-improvement

```markdown
Good evening everyone! Tonight in my free time, I was reading <source> about <main keyword>.

<1–2 paragraphs: the story or problem that makes it interesting, with my own angle.>

Since I need to record a lot of stuff so I can remember it properly, here are <N> <ideas> on <main keyword>.

## 1. <Idea phrased with a keyword variant> 🤔

<Plain explanation.>

**Extra Example:** <everyday analogy: office, kost life, Dota, Jakarta traffic>.

## 2. <Idea>

> "<Short quote from the source>"
>
> – <Author>

<What it means in practice.>

## Conclusion: <One action>

<1–2 paragraphs.> **Actionable takeaway:** <one thing to do tonight>.

Huge credit to [<Source title>](<link>).

That's all for today, folks! Thanks for reading. I'll catch you in the next post.

> "<Quote>"
>
> – <Author>
```

Emoji at the end of headings is fine here, not in tutorials.

## C. Tutorial / series part (SQL, pandas, Rust, Excel, ML)

~~~markdown
Hello everyone! Welcome back to the **Intermediate SQL** series. In the previous post, we <recap in one line, linked>. Tonight we are going to <goal with main keyword>.

## 1. <Concept>

<Why it matters, 2–3 sentences, ideally a real-work moment: "At the office I…">

```sql
-- PostgreSQL
SELECT COUNT(*) AS total_rows
FROM aapl_historic_stock_price;
```

<One line on what the output shows.>

> **Note:** <common pitfall>

**Extra Example:** <the same idea in Excel or pandas terms>.

## 2. <Next concept>

## Quick Reference

| Task | Function | Example |
|---|---|---|

## In Summary

<2–3 sentences.> In the next post, we will dive into **<next topic>** ([link when it exists]). See you in the next post!

> "<Quote>"
>
> – <Author>
~~~

- Every code block has a language; name the SQL dialect once.
- Outputs as Markdown tables, ≤ 5 rows.
- Keep the series frame identical in every part (greeting, takeaways, In Summary, sign-off, quote). Intermediate SQL 5 and 6 lost it; don't repeat that.
- Link previous and next parts; add `colab` / `notebook` / `dataset` when there's a practice file.

## D. Dota (patch breakdown, pro scene, guide)

```markdown
Hello everyone! FINALLY, a new patch. Let's theory craft and break down **Dota 2 Patch X.XX** (released <date>).

## 1. Global Mechanics: <biggest change>
### A. <Sub-area>
- **<Change>:** `old → new`

**Impact:** <what changes in actual games>.

## 2. Hero Changes / Item Changes / Day 1 Meta

## In Summary
<What to pick, what to avoid.>

That's all for today, folks! Thanks for reading. I'll catch you in the next post.

> "<Hero voice line>"
>
> – <Hero>
```

## E. Tool review / "I tried X" / "Why I built X"

```markdown
Good evening everyone! Tonight in my free time, I was poking around <repo/tool> and <what surprised me>.

## 1. What It Is
## 2. How I Set It Up        (real steps, versions, how long it took)
## 3. What It's Good At      (my own screenshots)
## 4. Where It Falls Short   (honest limits, bugs, cost)
## 5. Who Should Try It
## In Summary
```

For my own projects (SaltBlock, BlogWriter, the arcade): the problem I had → design choices → what I'd do differently. Say what I did *not* test.

## F. News

Same spine as B, but: open with why *I* care (not a press-release sentence), date every claim, and end with `## Sources` (outlet, date, title, link) before the sign-off.

## G. Micro Salt note

```markdown
---
layout: post
title: ""
date: 2026-12-07 21:30:00 +0700
---
One to five sentences. A thought, a link, a small win. #hashtag
```
