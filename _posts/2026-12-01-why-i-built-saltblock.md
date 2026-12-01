---
title: "Why I Built SaltBlock, My Own Time-Blocking App"
lang: en
excerpt: "I kept ending my days busy but with nothing finished, so I built SaltBlock: a small time-blocking app. The story, the science, and how I use it."
takeaways:
  - "Time blocking means giving every task a time slot on your calendar, not just a spot on a to-do list."
  - "The science behind it is about its parts: specific when-and-where plans, writing tasks down, and protecting focus from task switching."
  - "The biggest trap is underestimating time: students in one study took 55.5 days for a thesis they estimated at 33.9 days, so always leave buffers."
  - "SaltBlock is my free web app for daily and weekly time blocks, with Indonesian holidays, Dropbox sync and Google Calendar built in."
  - "Design first, code later: showing mockups before building saved me from rebuilding things I didn't actually want."
header:
  teaser: /assets/images/why-i-built-saltblock/teaser.webp
comments: true
share: true
categories:
  - Self Improvement
tags:
  - productivity
  - time blocking
  - self improvement
  - side project
  - web app
---

Hello everyone! It's been a while since my last self-improvement post. Tonight I want to share a small side project that started from a very personal problem: my days kept disappearing.

You know that feeling when you're busy from 07:30 until the office lights go off, answering chats, joining meetings, fixing a query here and there… and then at night you look at your to-do list and the important stuff is still sitting there, untouched? Yeah. That was me, almost every day.

So I did what any data analyst with too much curiosity would do: I read the research, tried paper templates, got annoyed, and then built my own app. It's called **SaltBlock**. As usual, I need to record a lot of stuff so I can remember it properly, so grab a coffee. This one has a lot of pictures 😄

## 1. Busy All Day, Done Nothing 😵

My workday at the bank is not exactly calm. Requests come from everywhere: a "quick" data pull, a dashboard fix, *"bisa cek angka ini?"* ("can you check this number?"), plus meetings that could have been an email. Each one is small. Together, they eat the whole day.

![An illustrated workday full of chats, meetings and small requests, with zero deep work]({{ site.baseurl }}/assets/images/why-i-built-saltblock/busy-day.webp)
*Not real data, but honestly not far from it either.*

The problem wasn't laziness. My to-do list told me **what** to do, but never **when**. So whatever arrived last always won, and the big task (the one that needs two hours of real thinking) kept getting pushed to "later". Later never came.

**Extra Example:** It's like playing Dota and only reacting to whatever is happening on the minimap. You run to every fight, you never farm, and at minute 30 you're the carry with a Wraith Band and a sad face.

## 2. What Is Time Blocking, Anyway? 🧱

**Time blocking** is simple: instead of keeping a list of tasks, you give each task its own slot on your calendar. 07:30–09:00 is "write the Q4 report". 09:00–09:30 is "reply to all chats at once". 11:30 is lunch. Done.

![A messy to-do list next to the same tasks placed into time blocks]({{ site.baseurl }}/assets/images/why-i-built-saltblock/todo-vs-block.webp)

Cal Newport is probably the most famous fan of this method. After reading him, I tried the printable version: a daily sheet with "Top 3 Priorities", a "Task Dump" box and half-hour slots, plus a weekly sheet with Morning, Afternoon, Night and Notes rows.

Not gonna lie, it worked. My days felt way more under control. But paper has problems. I'd leave the sheet at the office, or my plan changed and the page turned into a mess of crossed-out lines.

**Extra Example:** A to-do list is a shopping list. Time blocking is a shopping list *plus* a route through the supermarket. You buy the same stuff, but you stop walking back to the dairy section three times.

## 3. Is It Actually Backed by Science? 🔬

Before building anything, I wanted to know whether this is real or just productivity-influencer hype. The honest answer: there is no big randomized trial of time blocking itself. But the method is built from pieces that are well studied. Here's the snack-size version:

![Six research findings behind time blocking, as cards with big numbers]({{ site.baseurl }}/assets/images/why-i-built-saltblock/research-overview.webp)

Now let's open each snack one by one.

### A. Specific plans beat good intentions

Psychologists call "I will do X at time Y in place Z" an **implementation intention**. A [review by Sheeran](https://cancercontrol.cancer.gov/brp/research/constructs/goal_intent_attain.pdf) found that people act on their good intentions only about 53% of the time. Ouch.

![A 10 by 10 grid: 53 squares became action, 47 stayed "nanti aja"]({{ site.baseurl }}/assets/images/why-i-built-saltblock/intention-gap.webp)

The good news: a [meta-analysis by Gollwitzer and Sheeran (2006)](https://search.worldcat.org/title/Implementation-Intentions-and-Goal-Achievement:-A-Metaanalysis-of-Effects-and-Processes/oclc/4922448186) across 94 tests found that these when-and-where plans have a medium-to-large effect on actually reaching goals (d = 0.65). And a time block is literally a when-and-where plan.

### B. Writing it down quiets your brain

You know how unfinished tasks pop into your head in the middle of a meeting? "Eh, udah bayar listrik belum ya?" ("Wait, did I pay the electricity bill?") [Masicampo and Baumeister (2011)](https://pubmed.ncbi.nlm.nih.gov/21688924/) showed that unfinished goals cause those intrusive thoughts, and that simply **making a specific plan** for them made the effect disappear.

![Before: a brain with 10 open tabs. After: a Task Dump and one task in focus]({{ site.baseurl }}/assets/images/why-i-built-saltblock/brain-tabs.webp)

That's exactly what the Task Dump plus time slots does. You don't have to finish the task to calm down. You just have to give it a place.

### C. Switching tasks leaves crumbs in your head

Professor [Sophie Leroy calls it **attention residue**](https://www.uwb.edu/business/faculty/sophie-leroy/attention-residue): when you jump from task A to task B, part of your attention stays stuck on A.

![Task B still carries residue from task A; a fragmented day vs one 90-minute focus block]({{ site.baseurl }}/assets/images/why-i-built-saltblock/attention-residue.webp)

So bouncing between chats, Excel and meetings every ten minutes makes every task a bit worse. Longer single-task blocks, with small stuff batched together, help a lot.

### D. A real company tried it

Atlassian ran a [calendar redesign experiment](https://www.atlassian.com/blog/distributed-work/calendar-redesign-experiment) with their own employees. People who redesigned their calendars set aside 49% more time for specific types of work, declined 17% more meetings, and spent 13% (about 1.5 hours) less time in meetings.

![Bar chart: +49% time blocked, +17% meetings declined, −13% time in meetings]({{ site.baseurl }}/assets/images/why-i-built-saltblock/atlassian.webp)

It's a company study, not peer-reviewed, but still nice to see time blocking survive contact with a real office.

> **Note:** You might see the claim that people who time block "finish 53% more tasks". I couldn't find a clear original study for that number, so I don't count it.

### E. The catch: we are terrible at guessing time

This one hurt. In the [planning fallacy study by Buehler, Griffin and Ross (1994)](https://bear.warrington.ufl.edu/brenner/mar7588/Papers/buehler-et-al-1994.pdf), 37 students estimated how long their thesis would take. On average they said 33.9 days. Even their "everything goes wrong" scenario was 48.6 days. The actual average? **55.5 days.** Only about 30% finished within their own estimate.

![Bar chart: best case 27.4 days, estimate 33.9, worst case 48.6, actual 55.5]({{ site.baseurl }}/assets/images/why-i-built-saltblock/planning-fallacy.webp)

Holy molly, reality beat even the worst case. The bias did shrink when people connected their estimate to their past experience.

**Impact:** time blocking only works with buffers between blocks and a habit of comparing "plan vs actual". That became a design rule for my app.

## 4. So I Built SaltBlock 🛠️

At some point I thought: why not combine the paper templates I liked with everything I just learned? So I built **SaltBlock**, a small web app that opens in the browser. No install, no account needed.

![SaltBlock daily view, timeline with Google events, and weekly view]({{ site.baseurl }}/assets/images/why-i-built-saltblock/screens.webp)

Here's what it does:

- **Harian (Daily):** 3 priorities with a progress ring, a Task Dump, and a timeline in 30-minute blocks. Drag a task from the Task Dump straight into a time slot. My work hours (07:30–16:30) are shaded, and a live "now" line moves through the day.
- **Mingguan (Weekly):** the paper weekly sheet, digital. Morning, afternoon, night and notes for each day.
- **Workday routines:** waking up at 05:30 and lunch at 11:30 get added automatically, but only on working days.
- **Indonesian holidays:** national holidays and *cuti bersama* from the SKB 3 Menteri are built in, so my "workday" logic doesn't break on Lebaran or Christmas.
- **Dropbox sync:** my phone and laptop show the same plan. If I edit the same day on both, the newest version wins and the other one is kept, not deleted.
- **Google Calendar:** real meetings show up as locked blocks, so I plan around them instead of pretending they don't exist.
- **Carry over:** one tap moves unfinished stuff to tomorrow. Planning fallacy, remember?

The whole UI is in Bahasa Indonesia, in my favourite blue palette.

## 5. How I Built It (Design First, Code Later) 🧪

This part is mostly for future me, so I don't forget how it all came together.

![Six steps: research, paper templates, design first, M1 app, M2 Dropbox, M3 Google Calendar]({{ site.baseurl }}/assets/images/why-i-built-saltblock/build-journey.webp)

Full disclosure: I built it together with Claude. I made the decisions, tested everything and reviewed every screen, and Claude wrote most of the code. Honestly, it felt like having a very fast junior dev who never complains about revisions, wkwk.

The steps, roughly:

1. **Research first, in Markdown.** I asked for the research as a plain `.md` file, so I could read it, keep it and turn it into this post later.
2. **Paper templates.** I tested the daily and weekly sheets for real before deciding what the app needed.
3. **Design first.** This was my one lesson learned the hard way. The first version got built before I saw any design, and I didn't like that. From then on, every feature started with a mockup that I approved before a single line of code was written.
4. **M1 (the app):** daily and weekly views, routines, holidays, animations, everything saved on the device.
5. **M2 (Dropbox):** I created a Dropbox app with "App folder" access, so SaltBlock can only see its own folder. Login happens once per device, without any secret key in the code.
6. **M3 (Google Calendar):** Google gives every calendar a "secret address in iCal format". A tiny function on Vercel fetches it, and the app turns it into locked blocks.

And here's what it looks like under the hood:

![Phone and laptop sync through a Dropbox app folder; Google Calendar flows through a small Vercel function]({{ site.baseurl }}/assets/images/why-i-built-saltblock/architecture.webp)

The tech is boring on purpose: plain HTML, CSS and JavaScript, no build step, no database, no monthly bill. My data lives on my device and in my own Dropbox. For a personal tool, boring is a feature.

## 6. Making It Fun (Because Discipline Alone Doesn't Last) 🎉

I know myself. If an app feels like homework, I'll stop opening it after a week. So I made SaltBlock a bit playful:

- Checking a priority throws a little confetti, and the phone gives a small vibration.
- Finishing all 3 priorities shows a trophy screen: "Hari yang hebat!" ("What a great day!")
- A 🔥 streak counts how many days in a row I finished all three.
- Swipe left or right to change days, and blocks pop in when you drop them.

![The celebration screen after finishing all 3 priorities]({{ site.baseurl }}/assets/images/why-i-built-saltblock/celebrate.webp)

Is it childish? Kinda. Does it work on me? Yes, absolutely :v

## 7. How to Actually Do It (Steal My Loop) 📅

Whether you use SaltBlock, Google Calendar or a piece of paper, this is the loop I follow now. It takes about ten minutes a day.

![Four steps: Sunday night weekly plan, nightly 3 priorities, morning blocks, end-of-day review]({{ site.baseurl }}/assets/images/why-i-built-saltblock/daily-loop.webp)

1. **Sunday night:** write down the big events of the week (meetings, deadlines, that pottery class).
2. **Every night before sleep:** pick tomorrow's 3 priorities and dump every small task into the Task Dump. My brain gets quiet after this, thanks to Masicampo and Baumeister.
3. **Morning:** put the priorities into my best hours, usually before 11:00 when my head is still fresh. Chats and email get their own blocks.
4. **End of day:** tick what's done, carry over the rest, and notice how far off my estimates were.

A few rules that keep it realistic: 90-minute blocks for deep work, 10–15 minutes of buffer between blocks, and about 20% of the day left unplanned for the "bisa cek angka ini?" moments.

**Extra Example:** It's like a jungler's farm route. You still react when a fight happens, but you always know where to go next when it's quiet.

## In Summary

Time blocking isn't magic. It's just a way to turn "I should do this" into "I will do this at 09:00". The research behind its parts is solid: specific plans, writing things down, and protecting your focus. The one thing to watch is our very human habit of underestimating time, so leave buffers and be kind to yourself when a block runs over.

If you want to try it, SaltBlock is live at **[saltblock-sooty.vercel.app](https://saltblock-sooty.vercel.app/)**. It works right away in your browser and saves your plan on your own device. Or just grab a piece of paper tonight, write your 3 priorities for tomorrow, and give each one a time. That's the whole trick.

That's all for today, folks! Thanks for reading. I'll catch you in the next post.

> "While we are postponing, life speeds by."
>
> – Seneca
