---
title: "5 Mental Models for Problem Solving: What Actually Works"
lang: en
excerpt: "Five classic mental models for problem solving—from First Principles to Six Thinking Hats—explained simply, with real sources and two funny graphic fact-checks."
takeaways:
  - "First Principles and the Feynman Technique are solo tools: strip a problem down to raw facts, then explain it without jargon to expose blind spots."
  - "The Socratic Method and Hegelian Dialectic help you stress-test assumptions and merge two competing options instead of picking sides prematurely."
  - "Six Thinking Hats keeps group meetings from turning into ego battles by making everyone evaluate facts, risks, and ideas in parallel."
  - "Chaining all five models in sequence turns a pile of buzzwords into a repeatable workflow for hard decisions."
header:
  teaser: /assets/images/Gemini_Generated_Image_dn14cadn14cadn14.jpeg
comments: true
share: true
categories:
  - Self Improvement
tags:
  - mental models
  - problem solving
  - critical thinking
  - decision making
  - self improvement
---

I saved a five-slide infographic on mental models for problem solving tonight, and two of the diagrams turned out to be hilariously wrong.

Honestly, my brain loves collecting pretty cheat sheets and then forgetting them the second a 15.00 meeting goes sideways. Still, the five frameworks behind that viral carousel—**First Principle Thinking**, **the Feynman Technique**, **the Socratic Method**, **Hegelian Dialectic**, and **Six Thinking Hats**—are legitimately useful once you strip away the fluff and check where they actually come from.

Here is how each model works in plain English, the real research behind them, and how to chain all five together the next time you are stuck.

## 1. First Principle Thinking: Break It Down to Raw Parts 🤔

![]({{site.baseurl}}/assets/images/1st-principle.jpeg)

In 2012, everyone assumed electric vehicle battery packs would stay stuck around $600 per kilowatt-hour because that was the historical market price. Instead of negotiating supplier discounts, Elon Musk broke a battery down to its raw periodic-table ingredients on the London Metal Exchange—cobalt, nickel, aluminum, and carbon—and realized the materials themselves only cost about $80 per kilowatt-hour. The bottleneck wasn't physics; it was manufacturing.

That is First Principle Thinking. Most of the time, we reason by analogy: we look at how a dashboard, a query, or a workflow was built last year and copy it with tiny tweaks. First principles force you to separate verified facts from inherited assumptions and rebuild from the bottom up.

Philosophically, this goes back to [Aristotle's *Metaphysics*](https://plato.stanford.edu/entries/aristotle-metaphysics/), where he defined a first principle (*archē*) as the first basis from which a thing is known, and later [René Descartes's *Meditations*](https://plato.stanford.edu/entries/descartes-epistemology/), where he systematically doubted every belief until he hit bedrock certainty.

## 2. The Feynman Technique: Test Your Understanding Simply

![]({{site.baseurl}}/assets/images/feynman-techniques.jpeg)

Your brain is a pretty good con artist—it tricks you into thinking you understand a concept just because the jargon sounds familiar. Nobel laureate physicist Richard Feynman kept a literal notebook titled *"Things I Don't Know"* and refused to accept he understood an equation until he could explain it cleanly to a freshman, a habit documented in [James Gleick's biography *Genius*](https://www.penguinrandomhouse.com/books/60917/genius-by-james-gleick/).

The loop takes four steps:

1. Pick one concept and write what you know about it.
2. Explain it out loud as if teaching someone with zero background.
3. Notice where you stutter, hand-wave, or hide behind buzzwords.
4. Go back to the source material for that exact gap and simplify again.

Cognitive science backs this up. Research on the [Protégé Effect by Chase et al. (2009)](https://link.springer.com/article/10.1007/s10956-009-9180-4) found that students who study material expecting to teach it score significantly higher and organize knowledge better than those studying just for themselves. Earlier work on the [Self-Explanation Effect by Michelene Chi et al. (1989)](https://onlinelibrary.wiley.com/doi/abs/10.1207/s15516709cog1302_1) showed the same pattern: top problem-solvers constantly pause to explain steps to themselves, catching hidden holes early.

**Extra Example:** Say you are explaining a credit scoring model or a SQL window function to a non-technical stakeholder. If you have to say *"it partitions the frame and aggregates over a rolling offset,"* you haven't translated it yet. When you can say *"it compares each customer's spending this month against their own three-month average without collapsing the rows,"* you actually own the concept.

## 3. The Socratic Method: Question Your Assumptions 🔍

![]({{site.baseurl}}/assets/images/socratic-method.jpeg)

Remember how a five-year-old can dismantle an adult's logic in thirty seconds just by asking *"Why?"* five times in a row? Socrates turned that into an art form in ancient Athens. Instead of lecturing people, he asked targeted questions until his conversation partner realized their own definition contradicted itself—a method [Plato recorded in early dialogues like *Euthyphro*](https://plato.stanford.edu/entries/socrates/).

Modern psychology borrowed this directly. In [Aaron T. Beck's Cognitive Behavioral Therapy](https://beckinstitute.org/about/understanding-cbt/), therapists use "guided discovery" (Socratic questioning) to help people test rigid automatic thoughts against actual evidence rather than just telling them to think positively.

Quick fact-check on the viral graphic I saved tonight: the diagram above the Socratic Method caption numbers its steps `1 -> 2 -> 2 -> 4 -> 5` (skipping `3` completely) and accidentally draws **Aristotle's inductive-deductive scientific loop** instead of Socratic questioning. The advice underneath is still right, tho: before rushing to defend a conclusion, ask *"What would have to be true for this belief to be wrong?"*

## 4. Hegelian Dialectic: Merge Two Competing Ideas

![]({{site.baseurl}}/assets/images/hegelian-dialectic.jpeg)

When two strong opinions collide—ship fast versus write thorough tests, or draft for early-game tempo versus late-game scaling in Dota—most discussions turn into a tug-of-war. To put it simply, Hegelian Dialectic assumes both sides hold part of the answer and part of a blind spot.

| Stage | Role in a Decision | Practical Example (Data Workflow) |
| --- | --- | --- |
| **Thesis** | Initial position or default habit | "Build every ad-hoc report manually in Excel so we ship today." |
| **Antithesis** | Direct pushback exposing the flaw | "Stop doing manual Excel; build a full automated pipeline first." |
| **Synthesis** | Upgraded solution keeping the best of both | "Ship a clean SQL query template today, then automate only the recurring weekly tables." |

In [*Phenomenology of Spirit* (1807)](https://plato.stanford.edu/entries/hegel/), German philosopher G.W.F. Hegel called this movement *Aufhebung* (sublation)—a term meaning to cancel, preserve, and elevate at the same time. Fun trivia: Hegel actually disliked the rigid *"Thesis–Antithesis–Synthesis"* catchphrase; that exact three-word formula was popularized by his contemporary [Johann Gottlieb Fichte](https://plato.stanford.edu/entries/johann-fichte/).

## 5. Six Thinking Hats: Run Better Group Decisions 🎩

![]({{site.baseurl}}/assets/images/6-think-hats.jpeg)

> "If everyone looks in the same direction at the same time, you get parallel thinking instead of adversarial argument."
>
> – Edward de Bono

Group brainstorms usually fail because everyone wears a different invisible hat at the same time. One person pitches a rough idea while someone else immediately shoots it down with edge cases and budget complaints. In [*Six Thinking Hats* (1985)](https://www.debono.com/six-thinking-hats), physician and psychologist Edward de Bono proposed forcing the entire room to wear one mental lens at a time for a few minutes before switching:

- **White Hat (Facts):** What data do we actually have, and what is missing?
- **Red Hat (Emotion):** What does our gut say right now, no justification needed?
- **Black Hat (Caution):** Where could this break, fail, or backfire?
- **Yellow Hat (Optimism):** What is the upside if this goes right?
- **Green Hat (Creativity):** What weird alternatives haven't we tried yet?
- **Blue Hat (Process):** What is the agenda, and what is our next concrete step?

That second graphic glitch I noticed? The viral illustration drew six random hats, split "Caution" and "Negative" into two separate hats, and forgot the **Blue (Process)** hat altogether. Ironically, skipping the process hat is the exact reason meetings drag on forever. Research on [groupthink by Irving Janis](https://www.britannica.com/science/groupthink) and cognitive biases in [Daniel Kahneman's *Thinking, Fast and Slow*](https://us.macmillan.com/books/9780374533557/thinkingfastandslow) shows why separating these modes works: scheduling dedicated time for the Black Hat makes dissent safe, while protecting Green Hat time stops premature cynicism from killing good ideas.

**Ask yourself before your next group call:**

1. Are we arguing because we disagree on the **facts** (White) or because we haven't voiced our **worries** (Black)?
2. Did anyone kill a new idea before we gave it two minutes of **optimism** (Yellow)?
3. Who is wearing the **Blue Hat** to call time and decide the next step?

## Conclusion: Chain Them Together Tonight

The viral carousel may have botched two of its diagrams, but putting all five frameworks in order gives you a surprisingly clean decision pipeline. Strip the problem down to raw facts with **First Principles**, check if you actually understand the pieces with the **Feynman Technique**, poke holes in your assumptions with the **Socratic Method**, merge trade-offs with **Hegelian Dialectic**, and align everyone else with **Six Thinking Hats**.

**Actionable takeaway:** Pick one messy problem sitting on your desk tonight and spend five minutes writing down only the undeniable facts versus the assumptions you have been treating as rules.

See you next post and stop being salty -v-

> "The first principle is that you must not fool yourself — and you are the easiest person to fool."
>
> – Richard P. Feynman
