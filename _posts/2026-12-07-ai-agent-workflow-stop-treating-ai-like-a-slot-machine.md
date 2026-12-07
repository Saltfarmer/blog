---
title: "AI Agent Workflow: Stop Treating AI Like a Slot Machine"
lang: en
excerpt: "Learn a simple AI agent workflow from Greg Isenberg using plain-text notes, reusable skills, and batch reviews so you stop repeating yourself."
takeaways:
  - "Store your context and work preferences in plain-text Markdown files so you can move them across any AI tool without starting from zero."
  - "Build reusable skill files whenever you repeat the same instructions twice, instead of fixing the same AI mistakes in every chat."
  - "Manage AI agents like a new intern by asking for pushback, grading drafts against real past work, and pairing heavy models with fast ones."
header:
  teaser: /assets/images/teaser_slot.jpg
comments: true
share: true
categories:
  - Self Improvement
tags:
  - ai agents
  - productivity
  - workflow
  - markdown
  - automation
---

Good evening everyone! Tonight in my free time, I was reading a thread by **Greg Isenberg** called *"How to get dangerously good with AI agents"*. Not gonna lie, at first I thought it was going to be another hype post telling me to install twelve sketchy browser extensions or buy some expensive prompt pack.

Honestly, I was pleasantly surprised. Instead of flexing fancy tricks, his whole point is that a good **AI agent workflow** has almost nothing to do with chasing the newest model. It comes down to how you set up plain-text notes and repeatable habits around the AI—basically treating it like a brand-new intern who knows nothing about your job yet.

Since I already spend half my week staring at messy queries and explaining things to stakeholders (and I forget half of what I read by Tuesday anyway), I boiled his thread down into 5 simple lessons.

---

## 1. Build a "Brain Folder" in Plain Text

Most of us treat AI like a magic slot machine. You type a vague prompt, pull the lever, and pray a decent draft pops out. When it doesn't, you sigh and paste three paragraphs of background info all over again.

Greg's fix is simple: put your personal context, rules, and current projects into plain-text Markdown files—things like `AGENTS.md`, `me.md`, or `how-i-work.md`. Because they are just plain text on your laptop, they aren't trapped inside one app's memory feature. Switch tools next month? Just point the new agent at the exact same folder.

![]({{site.baseurl}}/assets/images/brain_folder.jpg)

**Extra Example:** Imagine a new junior analyst joins your =team on Monday. Without a handover doc, they have no clue which table holds active accounts or why you hate pie charts. Give them a one-page cheat sheet on day one, and suddenly they stop asking basic questions every hour.

**Impact:** You stop paying the "context tax" at the start of every single chat session.

---

## 2. Do a 20-Minute Voice Dump (Then Patch the Gaps)

Writing a whole handbook from scratch sounds exhausting, especially after a long day at the office. Nobody wants homework after 17.00.

Instead, Greg suggests talking out loud for 20 minutes—answering simple questions about who you are, how you work, and what annoys you—and letting the AI sort that messy transcript into short, clean Markdown files. After that, whenever you catch yourself correcting the AI twice for the same mistake, you don't just fix it in the chat. You update the Markdown file so it never happens again.

![]({{site.baseurl}}/assets/images/voice_dumps.jpg)

**Extra Example:** It's just like debugging a recurring SQL report. If you keep manually filtering out test accounts every Monday morning, you're wasting your life. Put `WHERE is_test = 0` into the base view once and move on.

**Ask yourself:** What instruction have you typed into an AI chat at least three times this month?

**Impact:** Your personal handbook grows naturally from real friction instead of sitting half-finished in a notes app.

---

## 3. Turn Repeat Tasks Into Reusable "Skills"

Once you finally coach an AI through a recurring task and get an output you actually like, don't throw that session away. Save the step-by-step rules, formatting preferences, and two or three good past examples into a dedicated "skill" file.

Next time you need that task done, you just trigger the skill. The agent already knows the checklist, the tone, and the banned words before writing a single line.

![]({{site.baseurl}}/assets/images/reusabke_skills.jpg)

**Extra Example:** Think about playing Dota in low MMR versus an actual coordinated five-stack. In pubs, you have to ping Rosh, beg your support to buy dust, and explain the smoke timing every single game. With a good stack (or a saved skill), you just say "smoke mid" and everyone already knows their job.

**Impact:** Recurring work turns from a 15-minute back-and-forth argument into a one-line command.

---

## 4. Manage the Agent Like a Senior Lead

By default, AI models are polite yes-men. If you feed them a half-baked idea, they will happily cheer you on while driving straight off a cliff.

To actually get good work out of an agent, Greg recommends managing it like a real teammate:

- **Ask for pushback:** Explicitly tell it to poke holes in your plan and find blind spots.
- **Grade against reality:** Don't judge a draft by vibes—compare it side-by-side against real examples of your best past work.
- **Review in batches:** Stop babysitting every paragraph. Let it run and check progress twice a day (say, morning and late afternoon).

![]({{site.baseurl}}/assets/images/manage_like_manager.jpg)

**Extra Example:** If you've ever trained an intern, hovering over their shoulder every two minutes makes both of you miserable. Give them clear acceptance criteria, let them work for a couple of hours, and review the whole batch together.

**Impact:** You catch dumb mistakes early without getting stuck micromanaging every token.

---

## 5. Pair Heavy Models With Fast Models

Not every step in an **AI agent workflow** needs the biggest, slowest, most expensive model on the market. Using a heavyweight reasoning model just to clean up bullet points is like taking a Ferrari to buy nasi goreng down the street.

Use the smart, heavy model at the start and the end—planning the approach, writing tricky skill rules, and grading the final output. Let a fast, cheap model handle the repetitive grunt work in between.

![]({{site.baseurl}}/assets/images/model_routing.jpg)

**Extra Example:** In a data pipeline, you don't run a heavy Python ML script just to rename five CSV columns. You use lightweight SQL or bash for the plumbing and save the heavy compute for the actual modeling.

**Impact:** Your workflows run faster and cost way less without sacrificing final quality.

---

## In Summary

Getting good with AI agents isn't about secret prompts—it's just basic documentation and delegation. When you keep your context in plain-text files, save repeat tasks as skills, and review work in batches, the AI stops acting like a clueless stranger and starts acting like a reliable teammate.

**Actionable takeaway:** You don't need to build a massive folder system tonight. Pick just **one** annoying task you repeat every week, write down the rules and one good example in a plain `.md` file, and test it tomorrow.

Huge credit to **Greg Isenberg** for laying out such a practical breakdown in his original thread.

That's all for today, folks! Thanks for reading. I'll catch you in the next post.

> "You do not rise to the level of your goals. You fall to the level of your systems."
>
> – James Clear
