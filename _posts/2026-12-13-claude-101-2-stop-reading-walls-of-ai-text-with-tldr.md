---
title: "Claude 101 2 : Stop Reading Walls of AI Text With /tldr"
lang: en
series: "Claude 101"
series_order: 2
excerpt: "Part 2 of my Claude 101 notes: why telling Claude to be concise hurts reasoning, how the /tldr bottom-line pattern works, and one guardrail for numbers."
takeaways:
  - "Prompting Claude to be concise shrinks the space it needs to reason through hard problems, which lowers output quality."
  - "Let Claude do the full analysis first, then draw a line and append a 10-second decision block with a visual or table and one clear call."
  - "For financial or analytical summaries, force the bottom line to flag the single number or assumption Claude is least certain about."
  - "Workers often hide AI time-savers when company workflows punish speed with extra busywork instead of rewarding better decisions."
header:
  teaser: /assets/images/why-be-concise-fails.jpeg
comments: true
share: true
categories:
  - AI Tools
tags:
  - claude
  - prompt engineering
  - ai tools
  - productivity
  - workflow
---

Telling Claude to "be concise" feels like the obvious fix when it dumps 900 words on your screen, and it is also the fastest way to make its answers worse.

Welcome back to the **Claude 101** series. Last time in [Claude 101 1 : How Claude Works and How to Set It Up](https://saltfarmer.github.io/blog/ai%20tools/claude-101-1-how-claude-works-and-how-to-set-it-up/), I covered how token prediction, sycophancy, and initial workspace switches shape what comes out of the chat box. Today I am unpacking a different bottleneck from **Ruben Hassid's** *How to AI* post, [*tldr:*](https://ruben.substack.com/p/tldr)—what happens when you run everything through Claude and suddenly spend half your afternoon reading walls of AI text instead of making decisions.

Here is why shrinking the prompt backfires, how to structure a two-part `/tldr` response, and one extra check you should add whenever numbers are involved.

## 1. Why "Be Concise" Makes Claude Dumber

![]({{site.baseurl}}/assets/images/why-be-concise-fails.jpeg)

When you ask a language model to give you a three-sentence answer right away, you force it to commit to a conclusion before it has worked through the details. Because Claude generates one token at a time, writing out the messy reasoning steps is literally how it computes the right answer. Cutting its output length early is a bit like asking an analyst to state the final audit finding before running the reconciliation query.

Even when short summaries work once, twenty of them still pile up across a busy workday. You end up skimming twenty mini-essays and still wondering what you are actually supposed to approve or change.

The cleaner fix splits the job into two halves: let Claude write the full, thorough analysis first so its reasoning stays sharp, then require a hard divider line followed by a 10-second decision block at the very bottom.

## 2. The /tldr Pattern: Full Work Above, 10-Second Call Below

![]({{site.baseurl}}/assets/images/tldr-pattern.jpeg)

Instead of begging for fewer words, Ruben's `/tldr` workflow tells Claude to finish the whole task, make reasonable small calls on its own, and leave an executive snapshot below a horizontal rule.

To set it up as a reusable prompt or custom `SKILL.md` instruction, structure the output rules in five steps:

1. **Do the whole job first:** Let Claude write the complete analysis, draft, or code above the divider line with zero length caps.
2. **Draw a hard horizontal line (`---`):** Everything below this line must make sense even if you skip the entire report above it.
3. **Open with a full-word subject heading:** Name the exact topic and goal so you know which thread you are looking at three hours later.
4. **Format visually, never as a paragraph:** Use a Markdown table or short separated lines with blank spacing so your eyes can scan it in 10 seconds.
5. **List only actionable items and one decision:** State what is now ready, up to three judgment calls Claude made that you might want to override, anything unverified, and a single decision block (`Your call:`, `My pick:`, `Or:`).

You can paste this template at the bottom of any heavy prompt when you do not want to read an essay first:

```
[Goal: what you want and what it is for]
[Context: who it is for, what you already have, what good looks like]
If anything critical is missing, ask me up to 3 short questions first.

How to format every reply:
1. Do the full job first, as long as it needs. Make small judgment calls yourself and keep going.
2. Draw a horizontal line (---), then write a bottom line I can read alone in 10 seconds:
   - A short heading naming the subject and goal in full words.
   - Use a compact table or short separated lines—never a paragraph.
   - Only what I need to act: what is ready, up to 3 calls you made that I might change (numbered), and anything unchecked.
   - End with one decision on separate lines:
     Your call: <question + context>
     My pick: <recommended option>
     Or: <alternative option>
```

## 3. One Guardrail for Numbers and Financial Data

![]({{site.baseurl}}/assets/images/financial-guardrail.jpeg)

A 10-second bottom line has one dangerous side effect: when a summary looks clean and decisive, your brain stops verifying the math underneath. One reader in Ruben's comment section raised a sharp point for budgets and contracts—add a line forcing Claude to name **the single number or assumption it is least sure of**.

| Section | Standard Summary | Analyst-Safe `/tldr` Bottom Line |
| --- | --- | --- |
| **Deliverable** | Prose recap of findings | Status of output + Markdown comparison table |
| **Judgment calls** | Hidden inside paragraphs | Numbered list of up to 3 assumptions Claude made |
| **Risk check** | None (sounds 100% certain) | Explicit callout of the weakest number or missing field |
| **Next step** | Vague closing sentence | Single `Your call / My pick / Or` decision block |

**Extra Example:** Say you dump an unfamiliar branch expense table into Claude before a 15.00 review call. Above the line, Claude checks duplicate invoice patterns, date gaps, and threshold outliers. Below the line, the 10-second block shows a 3-row summary table, notes that it excluded weekend reversal entries on its own, flags *"Total vendor count (42) — unverified because 6 rows have blank tax IDs"*, and asks whether you want to export those 6 rows first or tighten the duplicate window.

## 4. Why Office Workers Hide Their AI Shortcuts

![]({{site.baseurl}}/assets/images/workplace-ai-adoption.jpeg)

Near the end of the post, Ruben points to [Anthropic's research on how people actually work with AI](https://www.anthropic.com/research), and one finding hits close to home for anyone working a 9-to-5 office job: many employees quietly hide their AI workflows from their managers.

Honestly, I get why. In most traditional workplaces, finishing a four-hour spreadsheet cleanup in twenty minutes does not earn you three hours of deep thinking time—it just earns you three more urgent ad-hoc requests before lunch. Until teams redesign how work is scoped and reviewed, people will keep treating AI prompts like personal survival gear rather than shared team habits.

Still, even if you keep your workflow strictly for yourself, separating *Claude's thinking space* from *your reading space* saves a surprising amount of mental energy by the end of the week.

## In Summary

Stop asking Claude to write less when you actually want to read less. Let it think at full length above the divider line, force a structured 10-second decision card at the bottom, and always make it flag the one number you should double-check before hitting send. Next post: **Claude 101 3**, where I will look at how to turn repeat prompts into clean `SKILL.md` files you do not have to copy-paste every morning.

Huge credit to [Ruben Hassid's *tldr:*](https://ruben.substack.com/p/tldr) for the original bottom-line workflow and prompt structure.

See you next post and stop being salty -v-

> "Simplicity is about subtracting the obvious and adding the meaningful."
>
> – John Maeda
