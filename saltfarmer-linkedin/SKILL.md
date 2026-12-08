---
name: saltfarmer-linkedin
description: Turn Candra's blog posts, projects, games, or other people's articles and repos into engaging LinkedIn posts in his voice (summarize, repost with his take, or carousel script), with hook, first-comment link, hashtags, visual and posting time. Use for any LinkedIn post, reshare, caption or carousel for Candra (Saltfarmer).
---

# Saltfarmer LinkedIn

Turn something Candra made or read into a LinkedIn post that people stop for, read to the end and comment on, in **his** voice. Candra (Gama Candra Tri Kartika, *Saltfarmer*) is a data analyst at an Indonesian bank who writes https://saltfarmer.github.io/blog/ and builds small tools and games. His audience on LinkedIn: data people, analysts, students and office workers in Indonesia and abroad.

## Output (always, in this order)

1. **Mode** used (see below) and **best slot** to post.
2. **Hook**: the first 1–2 lines (≤ 140 characters), the part shown before "…see more".
3. **Full post** in one plain-text code block, ready to paste, followed by its **character count** (target 700–1,600, sweet spot 1,000–1,500; max 3,000). Count it; don't guess.
4. **First comment**: the link(s) plus one line of context.
5. **Hashtags**: 3, already at the end of the post.
6. **Visual**: what to attach, size, and alt text (see *Visuals*).
7. **2 alternative hooks** to A/B test next time.

Plain text only: LinkedIn shows no Markdown, so no `**bold**`, no `#` headings, no tables. Use line breaks, short lines, and at most 3 emoji as bullets (1️⃣ 2️⃣ 3️⃣ or → ✅).

## Modes

| Mode | Input | What to write |
|---|---|---|
| **A. Blog → LinkedIn** | One of his posts (.md, pasted text or URL) | The 3–5 most useful points as a standalone post; the blog link goes in the first comment |
| **B. Repost / reshare** | Someone else's article, post, repo, paper or news | His take first (why it matters to *him*), then 3 key points in his words, credit the author by name; never just "check this out" |
| **C. I built this** | SaltBlock, BlogWriter, the arcade, a game, his site | The problem he had → what he built → 2–3 things he learned → honest limit → try-it link in first comment; attach a 15–30 s screen recording |
| **D. Carousel script** | A tutorial (SQL, Excel, pandas) | 8–10 slides (1080×1350): slide 1 = hook + promise, one idea per slide, last slide = recap + "full guide link in comments"; plus a short caption (500–900 chars) |

If the input fits several modes, pick one and say why in one line.

## Voice on LinkedIn

His blog voice, dialed for a professional feed: **70% Self Improvement teaching, 30% Journal honesty.**

Keep:
- First person, plain words, short lines. One honest aside in parentheses: "(yes, because it's for me)", "(not gonna lie, I was skeptical)".
- A real moment from office life or his own use: "busy from 07:30 until the office lights go off", "the 15.00 wall", "after 2 weeks of using it myself".
- Concrete numbers: "55.5 days vs 33.9", "1 GB to 105 MB", "99% accuracy, zero anomalies".
- A data-analyst angle: "since I look at data all day…", a SQL or Dota analogy where it fits.
- Light humour: one "LOL" at most.
- Personal claims only from what he wrote or told you. Never invent "I made this mistake" or how something made him feel; ask, or leave it out.

Change from the blog:
- No "Hello everyone! Tonight in my free time…" opener. **The first line is the point.**
- No swearing, no "PLEASE DONT READ THIS", no long feelings.
- Fix grammar fully: this is his professional identity.

Never:
- Name his employer, colleagues, internal projects, clients or real figures from work.
- Engagement bait ("Comment YES", "Agree?"), fake stories, made-up results, AI-speak ("game-changer", "delve", "unlock", "In today's fast-paced world").
- Use other people's logos, show screenshots or watermarked images as the main visual.

## Post structure

```
[HOOK: a number, a result, a pain or a confession. ≤ 140 chars.]
[Line 2: the twist or why it matters.]

[Context: 1–2 short lines. Why I care / where I met this problem.]

[Body: 3–5 points, one per line, each concrete.]
1️⃣ …
2️⃣ …
3️⃣ …

[Personal aside or honest limit: 1–2 lines.]

[Takeaway in one sentence.]

[A specific question people can answer from their own experience.]

#tag1 #tag2 #tag3
```

Hook formulas that fit him:
- **Number + twist**: "If 99% of your data is 'normal', a model that always says 'normal' scores 99% accuracy… and catches zero fraud."
- **Confession**: "I kept ending 10-hour days with my 3 real priorities untouched. So I built an app."
- **Before/after**: "My pandas script took 4 minutes. Polars did it in 9 seconds."
- **Surprising fact**: "A Transformer compressed 1 GB of Wikipedia into 105 MB. Decompressing it takes 7.5 days."

Questions that get real comments (not bait): "How do you plan your day: to-do list, calendar blocks or pure vibes?", "Which metric do you use when accuracy lies to you?", "What's the slowest step in your data pipeline right now?"

## Links

- **Never put the link in the post body.** Posts with external links get much less reach. Write the post so it's valuable without clicking.
- Put the link in the **first comment**, posted right after publishing: "Full write-up with code: <link>" / "Try it free: <link>".
- For Mode B, tag the author or company with @ only if they're on LinkedIn, and credit them by name in the body.

## Visuals

| Post | Attach | Size |
|---|---|---|
| Blog summary, news, reshare | The blog teaser (Saltfarmer teaser maker) or one clean chart | 1200×627, or 1080×1350 portrait (better on mobile) |
| Tutorial | PDF carousel, 8–10 slides | 1080×1350 |
| I built this | 15–30 s native screen recording + captions | 1080×1350 or 1920×1080 |
| Personal milestone | One real photo | 1080×1350 |

Style: Inter, Nusantara Blue `#0857C3` / Deep Navy `#042A61` / Mentari `#71C5E8`, one Amber `#C37408` accent, gc3k signature bottom-right. Always write **alt text**. No TV-show or brand logos, no AI images with someone else's watermark.

## Hashtags

Exactly 3, lowercase, at the end: 1 broad (`#dataanalytics`, `#productivity`), 1 specific (`#sql`, `#timeblocking`, `#imbalanceddata`), 1 community (`#learninpublic`, `#buildinpublic`, `#datacommunity`). Topic words in the text matter more than tags.

## Timing and routine

- Post **Tue–Thu, 16:00–18:00 WIB** (backup 11:00–12:00). Avoid weekends and Monday mornings.
- **2–3 posts a week**, not daily. Rotate: tutorial / self-improvement / I built this / repost.
- Stay **30 minutes** after posting: post the first comment, reply to every comment with a real answer.
- Before posting, leave 3–5 thoughtful comments on others' posts in data and analytics.

## Profile checks (suggest once, when relevant)

- Headline with a keyword and value: e.g. "Data Analyst | SQL, Python, Power BI | Writing about data & productivity at saltfarmer.github.io".
- Featured: the blog, SaltBlock, the arcade.
- Custom profile URL; About section in short, quotable paragraphs.
- Long posts (1,200+ words) can become a LinkedIn **Article** (indexed by Google) with a link back to the blog.

## Checklist before delivering

- [ ] Hook ≤ 140 chars, specific, no greeting
- [ ] 700–1,600 characters, counted
- [ ] No link in the body; link in the first comment
- [ ] At least one concrete number and one honest aside
- [ ] No employer, colleague or work data
- [ ] Ends with a takeaway + a real question + 3 hashtags
- [ ] Visual named with size and alt text; nothing copyrighted
- [ ] Grammar clean, voice still his

See `references/examples.md` for his past posts, what held them back, and rewritten versions.
