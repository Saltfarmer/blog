---
title: "Claude 101 3 : Prototyping and Slide Decks With Claude Design"
lang: en
series: "Claude 101"
series_order: 3
excerpt: "Part 3 of my Claude 101 notes: how Claude Design works, the video-to-slides hack, extracting a reusable DESIGN.md file, and why taste still matters."
takeaways:
  - "Claude Design lives at claude.ai/design on paid plans and burns through usage tokens fast, so treat it as a rapid prototyping tool rather than a casual chat box."
  - "Generating an animated summary video from a Markdown report before converting it into a slide deck forces visual pacing and produces cleaner slides."
  - "Extracting a DESIGN.md specification with Claude Cowork—or pulling one from getdesign.md—keeps fonts, colors, and components consistent across drafts."
  - "AI makes generating ten dashboard layouts cheap, which makes human taste—knowing which nine to throw away—the real bottleneck."
header:
  teaser: /assets/images/claude-design-access.jpeg
comments: true
share: true
categories:
  - AI Tools
tags:
  - claude
  - claude design
  - ui design
  - ai tools
  - workflow
---

I have zero natural talent for drawing, and my usual slide decks look like raw SQL tables pasted onto a plain white rectangle.

Welcome back to the **Claude 101** series. In [Claude 101 1 : How Claude Works and How to Set It Up](https://saltfarmer.github.io/blog/ai%20tools/claude-101-1-how-claude-works-and-how-to-set-it-up/) and [Claude 101 2 : Stop Reading Walls of AI Text With /tldr](https://saltfarmer.github.io/blog/ai%20tools/claude-101-2-stop-reading-walls-of-ai-text-with-tldr/), I covered how Claude thinks under the hood and how to keep long answers scannable. This time I am breaking down **Ruben Hassid's** guide on [*Claude Design*](https://ruben.substack.com/p/claude-design)—Anthropic's visual workspace at `claude.ai/design` that turns rough prompts and Markdown notes into interactive prototypes, slide decks, and short animated explainers.

Here is how to access it without draining your account cap in ten minutes, the weird video-to-slides trick that improves deck layouts, and how to lock in your own visual style with a `DESIGN.md` file.

## 1. Where Claude Design Lives and Why It Burns Tokens

![]({{site.baseurl}}/assets/images/claude-design-access.jpeg)

Unlike normal chat threads, Claude Design does not live inside the main `claude.ai` conversation window. It runs as a dedicated web interface at `claude.ai/design` powered by Anthropic's vision-capable Opus 4.7 model.

Two practical constraints matter before you open it:

- **Plan access:** Individual Pro and Max subscribers can sign in directly at `claude.ai/design`. On Team or Enterprise workspaces, it starts turned off—an admin has to enable it under *Organization settings → Capabilities → Anthropic Labs*.
- **Heavy token burn:** Rendering interactive layouts, multi-slide decks, and motion frames eats through your shared usage quota much faster than text chat. Write your rough outline in normal Claude first, then bring a clean brief into Claude Design when you are ready to build visuals.

## 2. Three Quick Tests and the Video-to-Slides Hack

![]({{site.baseurl}}/assets/images/video-to-slides-hack.jpeg)

Ruben highlights three fast experiments you can run in under two minutes each—landing page wireframes, pitch decks, and animated videos—plus one counterintuitive workflow that produces noticeably better slides.

Instead of asking Claude Design for a slide deck right away, run it through a two-step loop:

1. **Generate an animated video first:** Upload a clean Markdown report or paste a timestamped storyboard prompt, then ask for a 30-to-45-second animated explainer video.
2. **Convert that video into slides in the same thread:** Once the video renders with transitions and pacing, follow up with *"Now convert that video into a slide pitch deck."*
3. **Review and tweak:** Because the video step forces Claude to organize visual pacing before committing to static frames, the resulting slides look far less cramped than a direct text-to-deck prompt.

You can use this prompt structure whenever you want a quick animated explainer or visual prototype without vague results:

```
Create a 45-second animated explainer video for [topic] in 16:9.
Structure:
- 0-5s: Cold open title card with [main hook].
- 5-15s: The problem, highlighting [key stat or bottleneck].
- 15-30s: The solution, showing [how the workflow or architecture works].
- 30-40s: Three key outcome cards appearing one after another.
- 40-45s: Closing summary card with space for a logo at the bottom-right.

Visual style: Clean geometric shapes, white background, high-contrast palette,
kinetic typography for numbers, smooth camera pans, no stock photos, no emoji.
```

## 3. Building a Reusable DESIGN.md With Cowork

![]({{site.baseurl}}/assets/images/design-md-workflow.jpeg)

To put it simply, Claude Design defaults to generic "AI SaaS" templates unless you feed it clear visual rules. Ruben solves this by pairing **Claude Cowork** (on the desktop app) with a plain Markdown file called `DESIGN.md`.

| Workflow | Output Look | Iteration Speed |
| --- | --- | --- |
| **Prompting from scratch** | Generic templates that look like every other AI demo | Slow—you keep re-typing colors and font rules every turn |
| **Uploading `DESIGN.md`** | Consistent palette, typography, and component spacing | Fast—every screen inherits your brand rules automatically |

The 0-to-1 setup takes four steps:

1. **Collect your existing assets in one folder:** Drop in logos, old presentation slides, dashboard screenshots, or style guides.
2. **Extract `DESIGN.md` with Cowork:** Point Claude Cowork at that folder and ask it to analyze your fonts, hex colors, corner radii, component patterns, and layout conventions, then save the write-up as `DESIGN.md`. (If you want to borrow an existing brand aesthetic for inspiration, Ruben also notes community repositories like [getdesign.md](https://getdesign.md/) that store public `DESIGN.md` files.)
3. **Attach `DESIGN.md` inside Claude Design:** Upload that file alongside your prompt so every wireframe or slide deck follows your exact visual system.
4. **Iterate with branches and targeted edits:** Use chat tweaks for layout variations, click directly on canvas elements for pixel-level fixes, and save a branch before trying any risky redesign.

**Extra Example:** Say I want to mock up an internal audit monitoring dashboard without spending an afternoon nudging boxes in Figma. Instead of describing colors from memory, I drop a `DESIGN.md` specifying Nusantara Blue (`#0857C3`), Mentari Blue (`#71C5E8`), a single Amber (`#C37408`) alert accent, rounded cards, and `Inter` typography. Every chart card and KPI header comes out matching my existing reports on the first pass.

## 4. Honest Limits and Why Taste Still Matters

![]({{site.baseurl}}/assets/images/taste-over-templates.jpeg)

> "Claude Design builds 10 dashboards in 10 minutes. What it cannot do is tell you which of the 10 dashboards to ship for your specific users at this specific moment. That's taste."
>
> – Ruben Hassid

Even Ruben admits Claude Design is rough around the edges. Beyond burning usage tokens quickly, the interface still has bugs, gives less granular control than Figma, and some export buttons—like "Send to Canva"—have been unreliable at launch (exporting to PDF, PPTX, standalone HTML, or a Claude Code bundle works much more consistently).

When generating layouts becomes cheap, the real work shifts from drawing rectangles to editorial judgment. Knowing which nine drafts look flashy but confuse your audience—and keeping the one clean layout that answers their question—is still your job.

**Before exporting your next deck or prototype, run these 3 checks:**

1. **Contrast and readability:** Ask Claude to audit text contrast and flag any WCAG 2.1 AA violations with exact hex fixes.
2. **Screen sizes:** Generate desktop and mobile views if the layout will be opened outside a conference room projector.
3. **Message clarity:** Strip out any chart or decorative card that does not support the single decision your audience needs to make.

## In Summary

Claude Design works best when you treat it as a fast visual translator rather than a mind reader. Draft your logic in normal text first, use the video-to-slides trick or a `DESIGN.md` file to keep layouts disciplined, and save your energy for choosing the cleanest version before exporting to HTML, PDF, or PPTX. Next post: **Claude 101 4**, where I will look at how to package repeatable prompts and checklists into modular `SKILL.md` files.

Huge credit to [Ruben Hassid's *Claude Design*](https://ruben.substack.com/p/claude-design) for the hands-on tests, `DESIGN.md` workflow, and prompts.

That's all for today, folks!

> "Design is not just what it looks like and feels like. Design is how it works."
>
> – Steve Jobs
