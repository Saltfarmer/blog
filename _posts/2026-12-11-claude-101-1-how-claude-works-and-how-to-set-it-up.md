---
title: "Claude 101 1 : How Claude Works and How to Set It Up"
lang: en
series: "Claude 101"
series_order: 1
excerpt: "Part 1 of my Claude 101 notes: how Claude predicts words, why it agrees too much, the setup switches to flip first, and the ASD-STE100 prompt trick."
takeaways:
  - "Claude predicts the next token statistically rather than reasoning like a person, which explains both confident hallucinations and polite sycophancy."
  - "Use Claude for long documents, natural writing, and local folder workflows via Desktop Cowork, while keeping ChatGPT or Gemini handy for voice and image generation."
  - "Flip three setup defaults early: run Opus on Medium effort for routine tasks, keep Memory on, and turn Rate Chats off on Team workspaces."
  - "Adding an ASD-STE100 constraint forces Claude to write short, active-voice documentation instead of bloated corporate prose."
header:
  teaser: https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcSikopKAe974AvUQ9KeDL1gf3XNrqUc85g4txVoHHh0K0dq5loQEYr-8Tc&s=10
comments: true
share: true
categories:
  - AI Tools
tags:
  - claude
  - prompt engineering
  - ai tools
  - productivity
  - documentation
---

98.75% of people have never opened Claude even once, and most of the remaining 1.25% still treat it like a slightly different ChatGPT box.

I spent some time reading through **Ruben Hassid's** *How to AI* guides—[*Claude For Dummies*](https://ruben.substack.com/p/claude-for-dummies) and [*How to Set Up Claude*](https://ruben.substack.com/p/how-to-set-up-claude)—and pairing his practical tips with the actual research papers behind them. I need to record a lot of stuff so I can remember it properly, especially since my default habit is bookmarking AI threads and never opening them again during a busy week.

This post kicks off my **Claude 101** series: how Claude actually thinks under the hood, which switches to flip on day one, and a 1980s aviation writing standard that stops AI from sounding like a bloated corporate memo.

## 1. What Is Actually Happening Under the Hood

![]({{site.baseurl}}/assets/images/under-the-hood.jpeg)

Claude is not sitting behind the screen thinking through your problem the way a colleague would. Built on the Transformer architecture from [Vaswani et al. (2017)](https://arxiv.org/abs/1706.03762), it predicts the next chunk of text over and over at massive scale. As [Bender et al. (2021)](https://dl.acm.org/doi/10.1145/3442188.3445922) famously pointed out, language models optimize for what *sounds* statistically plausible rather than what is factually verified. That is why Claude sounds equally confident when summarizing a quarterly report and when inventing a citation out of thin air.

Three mechanics explain almost every beginner frustration:

- **Sycophancy:** Claude is trained via human feedback to be helpful and polite. Research from Anthropic by [Sharma et al. (2024)](https://arxiv.org/abs/2310.13548) shows that models learn to mirror user biases because human raters subconsciously reward agreeable answers. If you pitch a flawed SQL logic or a shaky business assumption, Claude will happily say *"You're absolutely right"* unless you tell it to push back.
- **Tokens and context windows:** Every prompt, uploaded PDF, and reply gets sliced into subword chunks called tokens using methods like [Byte-Pair Encoding (Sennrich et al., 2016)](https://arxiv.org/abs/1508.07909)—roughly 500 tokens per page of text.
- **Memory fade in long threads:** Even with huge context windows, [Liu et al. (2024)](https://arxiv.org/abs/2307.03172) found an inverted-U attention curve ("lost in the middle"). Claude recalls details from the very start and very end of a long chat far better than instructions buried thirty messages ago.

## 2. Claude vs. ChatGPT and the Three Modes

![]({{site.baseurl}}/assets/images/claude-modes.jpeg)

You do not have to pick one AI tool and marry it. To put it simply, different models have different strengths depending on what is sitting on your desk.

| Task | Best Pick | Why It Wins |
| --- | --- | --- |
| **Natural writing & editing** | Claude | Less "corporate memo" filler, especially when given writing samples. |
| **Long PDFs (100–200 pages)** | Claude | Holds full document context cleanly in one pass. |
| **Local folder work** | Claude Desktop / Cowork | Reads your computer folders and writes files directly to disk. |
| **Voice mode & fast web lookup** | ChatGPT | Smoother real-time voice chat and quicker default search. |
| **Image generation** | Gemini or ChatGPT | Claude analyzes images well, but has no native image generator. |

Where Claude pulls ahead is how its three surfaces scale up from simple Q&A to background work. **Browser Claude** (`claude.ai`) is your standard chat window for quick drafts. **Desktop Claude** (Mac or Windows) connects to your local filesystem. Inside that desktop app sits **Cowork** (available on paid plans): you point it at a local folder, describe the finished deliverable you want, and it runs an agentic loop—similar to the [ReAct reasoning-and-acting framework (Yao et al., 2023)](https://arxiv.org/abs/2210.03629)—planning steps, asking clarifying questions, and building decks, spreadsheets, or HTML prototypes while you grab coffee.

## 3. Five Rules for Talking to Claude Without Losing Your Mind

![]({{site.baseurl}}/assets/images/prompt-rules.jpeg)

Most bad AI outputs come from treating the chat box like a vending machine instead of a junior analyst who needs clear direction.

1. **Be specific about constraints:** State the audience, format, and length cap upfront instead of asking for "a good summary."
2. **Paste examples instead of writing ten rules:** In [Brown et al. (2020)](https://arxiv.org/abs/2005.14165), researchers demonstrated that large language models adapt rapidly through few-shot examples in the prompt. Pasting two paragraphs you actually wrote anchors Claude's tone faster than abstract adjectives.
3. **Say what to do, not just what to avoid:** Telling Claude *"write like a Slack message to a teammate"* works better than *"don't sound too formal."*
4. **Start with two sentences and iterate:** Do not spend twenty minutes crafting a 500-word mega-prompt on your first try. Start short, inspect the draft, and steer it in follow-up turns.
5. **Open a fresh chat when things get muddy:** Once a thread turns into a tangle of corrections, copy the clean context into a new chat so old mistakes stop poisoning new replies.

**Extra Example:** Say you want Claude to summarize a 60-page audit regulation PDF. Instead of pasting *"Summarize this document,"* send: *"Summarize the attached PDF in 8 bullet points for a data analyst. Cite the exact page number in parentheses after each bullet, and list any missing data definitions at the bottom."*

## 4. The 20-Minute Setup Switches That Actually Matter

![]({{site.baseurl}}/assets/images/setup-switch.jpeg)

If you open a brand-new Claude account today, type `/setup` first. It triggers a built-in onboarding skill that walks through initial configuration step by step. Beyond that, four settings save headaches later:

- **Keep Effort on Medium for 80% of daily work:** Newer Claude models expose an effort control that adjusts how much hidden reasoning happens before answering. Research on test-time compute scaling by [Snell et al. (2024)](https://arxiv.org/abs/2408.03314) shows that extra reasoning tokens help hard logic problems, but burning High effort on routine emails only drains your usage cap faster.
- **Turn Memory ON, and leave it alone:** Under Settings, enabling memory lets Claude carry preferences across chats. On Team workspaces, warn admins never to toggle workspace memory off casually—doing so wipes everyone's saved memories permanently.
- **Turn Rate Chats OFF on work accounts:** Under [Anthropic's commercial terms](https://www.anthropic.com/legal/commercial-terms), Team and Enterprise plans do not train on your chats by default, *unless* you click the thumbs-up or thumbs-down icons under a reply, which sends that thread for feedback review.
- **Connect your core tools once via MCP:** Under *Customize → Connectors*, link your email/drive (Google Workspace or Microsoft 365), chat (Slack or Teams), and issue tracker. These run on the open [Model Context Protocol](https://modelcontextprotocol.io/), and Claude still asks permission before sending any external email.
- **Load reusable Skills:** Instead of copy-pasting long system prompts, upload modular `SKILL.md` instruction packages under *Customize → Skills* so Claude loads specialized checklists only when needed.

## 5. The ASD-STE100 Trick: Make Claude Write Like an IKEA Manual

![]({{site.baseurl}}/assets/images/asd-ste100.jpeg)

My favorite takeaway from Ruben's setup guide is a one-line prompt hack: whenever Claude explains something in dense tech jargon, reply *"Explain in ASD STE 100."*

[ASD-STE100 (*Simplified Technical English*)](https://www.asd-ste100.org/) is a real international specification created in the 1980s by European aerospace engineers so non-native English mechanics would not misread aircraft maintenance manuals. It works like a strict linter for prose: active voice only, one instruction per sentence, no multi-word noun piles, one literal meaning per word, and a hard cap of **20 words** for procedural steps (25 words for explanations).

| Version | Text |
| --- | --- |
| **Typical AI Draft** | *"To prevent regional outliers from skewing the overall branch risk distribution, the pipeline applies peer-group normalization segmented by branch tier prior to aggregating the final composite score."* |
| **ASD-STE100 Rewrite** | *"Large urban branches process more transactions than small rural branches. Because of this volume difference, raw counts flag large branches too often. The pipeline groups branches by size and type first. Then, the pipeline calculates a normalized risk score within each group."* |

ASD-STE100 deliberately strips away personality, so do not use it for personal essays or storytelling. For dashboard user guides, methodology SOPs, and executive notes, it cuts through ambiguity immediately.

**Try it tonight:** Grab one messy paragraph from a work doc or README you wrote this week, paste it into Claude, and add this constraint at the bottom:

```
Rewrite the text above using ASD-STE100 rules:
- Use active voice and imperative verbs for steps.
- Keep procedural sentences under 20 words and descriptive sentences under 25 words.
- Put only one instruction per sentence.
- Break up noun clusters (3+ nouns in a row) using prepositions.
- Use each word with only one literal meaning.
```

## In Summary

Starting with Claude gets much easier once you stop expecting mind-reading and treat it like a fast, slightly overly polite junior analyst. Understand how tokens and sycophancy shape its replies, lock in your privacy and effort defaults early, and keep the ASD-STE100 constraint ready whenever technical explanations get bloated. Next post: **Claude 101 2**, where I will test custom `SKILL.md` workflows and Desktop Cowork on actual data-cleaning tasks.

Huge credit to [Ruben Hassid's *Claude For Dummies*](https://ruben.substack.com/p/claude-for-dummies) and *[How to Set Up Claude](https://ruben.substack.com/p/how-to-set-up-claude)* for the original playbook and inspiration.

See ya!

> "The real problem is not whether machines think but whether men do."
>
> – B. F. Skinner
