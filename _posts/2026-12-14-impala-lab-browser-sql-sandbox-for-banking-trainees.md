---
title: "Impala Lab: Browser SQL Sandbox for Banking Trainees"
lang: en
excerpt: "How I built a 1.1 MB offline Apache Impala simulator in WebAssembly to teach SQL and audit cases to BFLP trainees with zero cluster access."
takeaways:
  - "You do not need a live Hadoop cluster or IT provisioning to teach Apache Impala syntax and banking data workflows."
  - "Wrapping SQLite WebAssembly with a regex query rewriter covers 95% of daily Impala quirks—including NDV, ILIKE, and SEMI JOIN—inside a single HTML file."
  - "Law graduates with zero coding background can solve multi-table anomaly cases in one afternoon when the dataset feels like real banking work."
header:
  teaser: /assets/images/teaser_impala_lab.jpeg
comments: true
share: true
categories:
  - Data Engineering
  - Journal
tags:
  - sql
  - apache impala
  - webassembly
  - data analytics
  - side project
---

Teaching SQL to trainees who have zero database access (and most of them even never touch SQL before) feels a bit like teaching someone to swim in a parking lot. On December 10, I had to run a hands-on SQL session for our new BFLP trainees—most of them fresh law graduates—without a single sandbox account ready.

Because they are still trainees, getting production or even staging credentials for Apache Impala is impossible until they are finally got accepted as permanent employee. Slides and static screenshots put people to sleep in ten minutes, and generic online SQL sandboxes use toy `employees` or `northwind` tables that look nothing like banking data. So I built [Impala Lab](https://saltfarmer.github.io/Impala-Lab/), a single-file browser simulator that runs completely client-side.

## 1. The Access Bottleneck Nobody Talks About

![]({{site.baseurl}}/assets/images/access-bottleneck.jpeg)

In a large bank, data governance is strict for good reasons. You cannot just hand out Hue or Impala credentials to a batch of incoming trainees on day one. No one knows for sure what are they are going to do with the data.

Usually, instructors work around this by showing query into boring slides or pasting CSV snippets into Excel. That falls apart the moment trainees need to debug a `GROUP BY` error or test how `LEFT JOIN` behaves on missing rows. I needed an environment where 30 laptops could open a link, write queries immediately, and break things safely without touching a real server.

## 2. How Impala Lab Works Under the Hood

![]({{site.baseurl}}/assets/images/under-the-hood-2.jpeg)

I wanted zero backend maintenance, so I packed the entire application into one standalone `impala-lab.html` file weighing roughly 1.1 MB. Everything executes inside the user's browser tab via WebAssembly.

| Layer | Implementation | What It Handles |
| --- | --- | --- |
| **SQL Engine** | `sql.js` 1.12 (SQLite 3.45 WASM) | Runs queries in-memory at near-native speed with zero network requests |
| **Impala Emulation** | Custom JS regex rewriter + UDFs | Translates `NDV()`, `ILIKE`, `LEFT SEMI JOIN`, `LEFT ANTI JOIN`, and float division (`a / b`) |
| **Synthetic Data** | Seeded PRNG (`mulberry32`) | Deterministically generates 10 banking tables (`nasabah`, `pinjaman`, `simpanan`, `transaksi`) |
| **Auto-Grader** | Result-set comparator | Checks query output by exact match, row order, or unique key sets |

Not gonna lie, writing regex rules to translate Impala syntax into SQLite felt sketchy at first. SQLite uses integer division by default (`5 / 2 = 2`), whereas Impala returns a `DOUBLE` (`2.5`), so the engine quietly rewrites `/` into `* 1.0 /` outside string literals. It also registers over 80 Impala scalar and aggregate functions—including `datediff`, `months_between`, `nvl`, `decode`, and `mask_hash`—plus simulated `EXPLAIN` plans and `COMPUTE STATS` metadata.

Because the data generator uses a fixed seed (`20261210`), every trainee gets the exact same 420 customers, 480 loans, and 4,568 timestamped transactions. When they write a query to catch an anomaly, their row counts match the answer key down to the decimal.

## 3. What Happened on December 10 With Law Graduates

![]({{site.baseurl}}/assets/images/december-10-session.jpeg)

Going into the December 10 session, I kept my expectations kinda low. Most of the BFLP trainees in the room came from legal backgrounds and had never written a line of SQL before that morning. Although there are also some of them with IT background. So it is helpfull for them to teach their friends.

Instead of lecturing on relational algebra, I let them work through progressive modules directly against realistic banking schemas—checking loan disbursements, monthly collectibility history (`kolektibilitas_bulanan`), and branch teller transfers. By the afternoon, they were chaining multi-table `JOIN`s and writing complex `WHERE` filters to isolate suspicious transaction patterns. Honestly, watching law majors debug `HAVING COUNT(DISTINCT ...)` faster than some junior analysts I know was a pleasant surprise.

**Ask yourself:** When was the last time you learned a query language by reading syntax slides instead of hunting for a real anomaly in messy tables?

## 4. Upgrading to v2: 63 Modules and Interview Challenges

![]({{site.baseurl}}/assets/images/v2-upgrade.jpeg)

Because the first batch cleared the basic and intermediate tracks faster than expected, I spent the weekend upgrading Impala Lab to v2 ahead of the next teaching cohort.

The curriculum now spans **63 structured lessons** across four read-only regional databases plus a writable `sandbox` schema:

1. **Foundations to Advanced:** 13 basic, 7 intermediate, and 9 advanced modules covering window functions, CTEs, and `SEMI`/`ANTI` joins.
2. **Real-World Interview Prep:** 7 SQL interview problems and 6 query optimization drills (using `EXPLAIN` and `SHOW COLUMN STATS`).
3. **Investigative Case Studies:** Multi-step anomaly hunting—tracking rapid post-disbursement transfers, shared phone numbers across borrowers, and mismatched cash collateral—culminating in cross-region challenges.

To stop trainees from just clicking "Show Answer" right away, the UI locks the solution button until they submit at least three distinct query attempts. Once they finish a track, it generates a verifiable progress code (`IL1-...`) with an FNV-1a checksum so I can check their completion without setting up a database backend.

But still, there are another batch of trainee next month I think, so I might need to update it with most common "dirty table" to make it more immersive and real.

## In Summary

Building a browser-based SQL lab solved an annoying onboarding bottleneck and turned a dry syntax class into an interactive investigation game. If you want to test your Impala queries or try the banking case studies yourself, open [Impala Lab](https://saltfarmer.github.io/Impala-Lab/) directly in your browser—no login required. Share it to me your achievement and enjoy learning hahaha.

See you next post and stop being salty -v-

> "Tell me and I forget, teach me and I may remember, involve me and I learn."
>
> – Benjamin Franklin
