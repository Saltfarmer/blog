---
title: "Winning BRI Data Community Story Telling #2"
lang: en
series: "Data Community Storytelling"
series_order: 1
excerpt: "How I built a 54-sheet credit risk dashboard in browser Tableau across nine weekday evenings and took 1st place after a 15-minute live interview."
takeaways:
  - "You do not need Tableau Desktop to build an interactive multi-page dashboard if you combine parameters, Dynamic Zone Visibility, and static background templates."
  - "Structuring a dashboard around an end user's decision sequence beats dumping twenty descriptive charts onto one screen."
  - "Always use a date parameter instead of a dimension filter when your calculations depend on prior-month comparisons or roll rates."
  - "Phrasing every chart title as a question and adding a one-sentence conclusion banner makes live presentations much easier to defend."
header:
  teaser: /assets/images/story-telling-banner.jpeg
comments: true
share: true
categories:
  - Journal
tags:
  - data storytelling
  - tableau
  - journal
  - data analytics
---

I somehow won 1st place in BRI Data Community storytelling #2 competition last week, mostly by building a 54-sheet Tableau workbook in a web browser after 6 pm and lunch time. Pretty wild, considering I started with a blank 55-field metadata sheet and zero access to Tableau Desktop. I would like to share and record the whole thing properly before my brain deletes it to make room for Monday's SQL queries.

## 1. Starting From a Blank Metadata Sheet and Browser Limits 😅

![]({{site.baseurl}}/assets/images/undraw_too-many-options_lpt0.png)

The whole thing started on October 11 with a 55-field credit risk metadata sheet, a fixed `1366×768` canvas requirement, and a submission deadline on October 21. Because I work a 7.30 – 16.30 schedule once you count the Jakarta commute, I only had roughly 3 hours on weekday evenings to figure out the domain story and build the charts.

To make things more fun, I only had access to browser Tableau (web authoring). A few things were missing right out of the box:

- No Forecast or Cluster tools in the Analytics pane
- No dashboard filter actions across sheets
- An "Edit Text" dialog that randomly refused to open in the browser

Instead of complaining about the missing desktop features, I drew the dashboard wireframes in PowerPoint at `1366×768`, exported clean slides as PNG backgrounds, and floated transparent worksheets on top of them.

## 2. Nine Evenings of Reworks, Dummy Data, and Broken Filters 🛠️

![]({{site.baseurl}}/assets/images/undraw_fixing-bugs_1ytu.png)

Between October 11 and October 19, the workbook grew into 54 sheets, 206 calculated fields, and 11 parameters. Things broke almost every night because real data never matches the field dictionary. Two columns in the source table turned out to be completely empty in the latest month, and regional office names had duplicate spellings that split historical trends in half.

My dumbest mistake happened early on when I filtered the reporting month directly on the sheet. That wiped out last month's rows from the view and promptly turned every month-over-month change and roll-rate projection into `0%`. I had to replace the date filter with a parameter (`p.Posisi`) so both the current month and prior month stayed alive in the underlying calculations.

To fake dashboard actions in the browser, I wired up Dynamic Zone Visibility containers controlled by a parameter and used transparent `1×1` PNG images for the navigation buttons. I also lost most of Sunday, October 18, which left a frantic sprint to finish the 13-slide Dataviz Charter on October 20—right after PowerPoint threw a "needs repair" error caused by a duplicated XML bullet tag on slide one.

## 3. Turning Raw Tables Into a Four-Step Audit Story 📊

![]({{site.baseurl}}/assets/images/11.4Analytics-01-1024x701.png)

Looking back, the technical workarounds were only half the battle. Most competition dashboards stop at describing what happened, leaving the reader to connect the dots (not that anyone reads this blog anyway, lol). Because the use case was aimed at internal auditors, I organized the five pages around the exact sequence of questions an auditor actually asks:

| Dashboard Page | Analytics Stage | Core Question Answered |
| --- | --- | --- |
| Summary | Descriptive | What happened to portfolio credit quality? |
| Root Cause (5 Whys) | Diagnostic | Why did it happen, and where is risk hidden? |
| Early Warning | Predictive | What happens next if current roll rates continue? |
| Action Plan | Prescriptive | Which branches should we audit first, and what do we test? |

The fifth page was a unit-level evidence drill-down so an auditor could inspect the exact branch and sector drivers behind the two top-priority branches narrowed down from hundreds of offices.

One rule from this build is worth stealing for any dashboard you make at work: **phrase every chart title as a question, and put a formula-generated one-sentence takeaway banner at the top of every page.** When someone opens a dashboard, they should know the conclusion in five seconds before touching a single filter.

> **Ask yourself:** If you stripped away all the filters and tooltips on your latest dashboard, could a teammate still tell you the main conclusion and the next action in under ten seconds?

## 4. The 15-Minute Data Storytelling Interview and 1st Place 🏆

![]({{site.baseurl}}/assets/images/undraw_video-call_i5de.png)

On November 19, I found out I was shortlisted—and the live on-camera interview was scheduled for the very next morning at 10:00 WIB. That meant one more late evening writing a 15-minute script, verifying every metric against the `.twb` XML, and fixing four sneaky tooltip and label bugs I caught at the last minute.

During the interview, I avoided reciting formulas. Instead, I explained the 7-signal Early Warning System like seven warning lights on a car dashboard: every triggered risk threshold adds points, and any branch scoring 60 or higher lands on the watchlist. When the final announcement deck came out on December 12, my entry was at the top of the Head Office League. Honestly, I was mostly just relieved the browser workarounds held together during the live demo.

## In Summary

Building a 54-sheet workbook in a browser after a 6–6 workday was exhausting, and I definitely lost some sleep over broken table calculations. Still, forcing every page to answer a concrete audit decision—from summary to root cause, projection, and branch-level test steps—turned a messy metadata sheet into something judges could immediately follow.

See you next post and stop being salty -v-

> "The greatest value of a picture is when it forces us to notice what we never expected to see."
>
> – John Tukey
