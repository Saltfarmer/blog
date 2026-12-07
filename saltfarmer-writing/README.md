# Saltfarmer Writing: setup

One bundle, two ways to use it. Built from your 27 Journal posts (voice), your previous `saltfarmer_writing_style.md` (structure), and the attached `article-writing` and `seo` skills (process and SEO rules, adapted to your Jekyll blog).

```
saltfarmer-writing/
├── SKILL.md                  # Claude skill entry point
├── GEMINI-GEM.md             # paste into a Gemini Gem
├── references/
│   ├── voice.md              # your Journal voice, with real lines
│   ├── post-types.md         # 7 templates
│   ├── seo.md                # SEO rules for saltfarmer.github.io/blog
│   ├── front-matter.md       # YAML rules, categories, series numbers
│   └── visual-style.md       # colours, Inter + Pacifico, signature
└── assets/
    ├── teaser-maker.html     # make 1200×630 teasers (double-click)
    └── gc3k-signature.svg    # your new signature as a vector
```

## Claude

- **claude.ai:** Settings → Capabilities → Skills → **Upload skill** → choose `saltfarmer-writing.zip`. Then just ask: "write a journal post about…", "SEO-check this draft…".
- **Claude Code:** unzip into `~/.claude/skills/` (or `.claude/skills/` inside your blog repo).
- **Claude Project instead of a skill:** upload `SKILL.md` and the `references/` files as project knowledge.

## Gemini

1. gemini.google.com → **Gems** → **New Gem**, name it "Saltfarmer Writer".
2. Paste everything below the line in `GEMINI-GEM.md` into **Instructions**.
3. Under **Knowledge**, upload the five files in `references/`.
4. Save. Try: "Draft a journal post about this week: <your notes>".

## Teasers

Double-click `assets/teaser-maker.html`, type the title, category and an optional handwritten note, pick dark or light, then **Download PNG**. It needs internet for the Inter and Pacifico fonts; offline it falls back to system fonts.

## Keeping it fresh

Update the series table in `references/front-matter.md` (and the one line in `GEMINI-GEM.md`) when you publish a new series part.
