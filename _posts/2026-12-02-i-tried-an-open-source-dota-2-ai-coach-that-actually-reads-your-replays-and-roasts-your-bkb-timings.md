---
title: "I Tried an Open-Source Dota 2 AI Coach That Actually Reads Your Replays (And Roasts Your BKB Timings)"
lang: en
excerpt: "Tired of blaming your team after losing a 50-minute pub? I dug into dota2.ai and its open-source repo to see how it turns raw .dem replay files into honest, hallucination-free Dota 2 coaching."
takeaways:
  - "Unlike basic stat trackers or generic chatbots, dota2.ai downloads and parses raw .dem replay files using 23 specialized tools and fact-checks every single timestamp in code."
  - "Dota 2 players can use it via the browser, DeepSeek Harness Desktop, or MCP servers to catch invisible game-losing habits like wasted BKB-piercing stuns and unspent gold."
  - "It is completely open-source, requires zero Steam login or VAC-risky overlays, and keeps personal tactical notes locally in your browser."
header:
  teaser: https://opengraph.githubassets.com/1/qianhaoq/dota2.ai
comments: true
share: true
categories:
  - Gaming
  - AI Tools
tags:
  - dota 2
  - open source
  - ai coaching
  - game analytics
---

Good evening everyone! Tonight in my free time, I was poking around GitHub repository [`qianhaoq/dota2.ai`](https://github.com/qianhaoq/dota2.ai) and testing its live web app [`dota2.ai`](https://dota2.ai/) about AI-powered post-match Dota 2 coaching.

![qianhaoq/dota2.ai GitHub Repository Preview](https://opengraph.githubassets.com/1/qianhaoq/dota2.ai)

We have all been there: you just survived a grueling 48-minute ranked game, your throne explodes, and you stare at the post-game scoreboard wondering *what on earth went wrong*. Traditional stat sites show you KDA, net worth graphs, and item timings—which is great until your 12-2 carry insists they played flawlessly while ignoring the fact that they jumped into 5 heroes without BKB twice in a row. Meanwhile, pasting a scoreboard screenshot into a regular chatbot usually results in hilarious hallucinations about patch numbers or made-up teamfights.

Since I need to record a lot of stuff so I can remember it properly, here are **5 cool things** I learned about how `dota2.ai` works, how you can use it to gain MMR, and whether there is anything sketchy hiding under the hood.

## 1. It Reads the Actual `.dem` Replay (Not Just the Scoreboard) 🕵️‍♂️

Most tools stop at the post-game summary. `dota2.ai` goes straight to Valve or Perfect World's replay servers, downloads the actual `.dem` replay file, and distills second-by-second hero positions, spell casts, BKB/immunity windows, Roshan timings, and objective conversions into a compact `~250 KB` structured trace.

![dota2.ai Evidence-First Pipeline](https://quickchart.io/graphviz?graph=digraph%20G%20%7B%20rankdir%3DLR%3B%20node%20%5Bshape%3Dbox%2Cstyle%3Dfilled%2Cfillcolor%3D%22%231e293b%22%2Cfontcolor%3Dwhite%2Cfontname%3D%22Arial%22%5D%3B%20A%5Blabel%3D%22Raw%20.dem%20Replay%22%5D%3B%20B%5Blabel%3D%22250KB%20Event%20Trace%22%5D%3B%20C%5Blabel%3D%22LLM%20Agent%20%2823%20Tools%29%22%5D%3B%20D%5Blabel%3D%22verifyReview%20Fact%20Gate%22%5D%3B%20E%5Blabel%3D%222D%20Minimap%20%2B%20Review%22%5D%3B%20A%20-%3E%20B%20-%3E%20C%20-%3E%20D%20-%3E%20E%3B%20%7D)

Instead of guessing from totals, the AI agent investigates the match across up to 28 reasoning steps using **23 specialized lookup tools** (`immunity_windows`, `death_context`, `save_report`, `siege_report`, `power_spikes`, and more). Even better, a deterministic `verifyReview` guardrail checks every clock timestamp and gold number against the raw replay data before showing it to you—stripping out any hallucinated claim automatically.

**Extra Example:** Think of traditional stat sites as reading the box score after a basketball game, while `dota2.ai` is like a coach sitting with a clicker, rewinding the game tape frame-by-frame to point out that your point guard stood out of bounds in the fourth quarter.

## 2. Four Ways to Use It (From Casual Pubs to Hardcore Grinders) 🎮

> "Every claim in a `dota2.ai` review comes from real replay evidence."
>
> – `qianhaoq/dota2.ai` Project Documentation

Whether you just want a quick reality check in your browser or want an AI assistant hooked straight into your terminal, the same engine powers four different interfaces in **English**, **Simplified Chinese**, and **Russian**:

![Supported Interfaces](https://img.shields.io/badge/Interfaces-Web%20App%20%7C%20DeepSeek%20Harness%20%7C%20MCP%20Server%20%7C%20CLI%20%26%20API-2563eb?style=for-the-badge)
![Supported Languages](https://img.shields.io/badge/Languages-English%20%7C%20%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87%20%7C%20%D0%A0%D1%83%D1%81%D1%81%D0%BA%D0%B8%D0%B9-059669?style=for-the-badge)

- **The Web App ([`dota2.ai`](https://dota2.ai/)):** Paste a Match ID or Steam friend code right in your browser. Zero setup, great for sharing 3-phase party recaps (available in both serious coach mode and lighthearted banter mode!).
- **DeepSeek Harness Desktop (`@qianhaoq/dsh-dota2ai`):** Ideal for ranked grinders. You paste a single setup prompt, plug in your own DeepSeek API key, and get unlimited local replay reviews on your own machine.
- **MCP Server (`io.github.qianhaoq/dota2-ai`):** Connects directly to Claude Code, Cursor, Gemini CLI, Codex, or VS Code so you can ask your coding agent to critique your last Ember Spirit game between commits.
- **CLI & JSON API:** Great for tinkering, scripting, or wiring custom post-match summaries into a Discord server.

## 3. It Catches "Invisible" Mistakes & Trains Your Game Sense 🧠

What makes this genuinely useful for climbing MMR isn't just raw data—it's how the tool forces you to think:

1. **Asks Before It Tells:** Instead of spoon-feeding you a wall of text, the web UI asks you a diagnostic question about a pivotal fight before revealing the coach's answer.
2. **2D Minimap Replay + Console Jump:** Every finding renders a second-by-second 10-hero 2D minimap animation directly from the replay trace, plus a one-click `dota_spectator_go_to_time` console command so you can jump straight to that moment inside the Dota 2 client.
3. **Cross-Match Habit Loop ("My Dota Cockpit"):** You can bind up to **5 Steam accounts** (your main, alt, or regular party stack) to track recurring bad habits across games. It pins a **Next-Game Focus Card** to your dashboard and checks your next match to see if you actually fixed it.

![Tool Comparison Chart](https://quickchart.io/chart?c=%7Btype%3A%27bar%27%2Cdata%3A%7Blabels%3A%5B%27Scoreboard%20Stats%27%2C%27Replay%20Parsing%27%2C%27BKB%20%26%20Spell%20Windows%27%2C%272D%20Minimap%20Evidence%27%2C%27Hallucination%20Guard%27%5D%2Cdatasets%3A%5B%7Blabel%3A%27Standard%20Stat%20Sites%27%2Cdata%3A%5B10%2C4%2C2%2C3%2C10%5D%2CbackgroundColor%3A%27%2364748b%27%7D%2C%7Blabel%3A%27Generic%20AI%20Chatbots%27%2Cdata%3A%5B5%2C0%2C1%2C0%2C2%5D%2CbackgroundColor%3A%27%23ef4444%27%7D%2C%7Blabel%3A%27dota2.ai%27%2Cdata%3A%5B8%2C10%2C10%2C10%2C10%5D%2CbackgroundColor%3A%27%2310b981%27%7D%5D%7D%2Coptions%3A%7Btitle%3A%7Bdisplay%3Atrue%2Ctext%3A%27Post-Match%20Coaching%20Capabilities%20%280-10%20Scale%29%27%7D%7D%7D)

**Extra Example:** Imagine trying to learn chess by only looking at whether you won or lost, versus having a grandmaster pause the board at move 19 and ask, *"Before I tell you what happened, why was moving your knight here a blunder?"*

## 4. Know Its Blind Spots Before You Rely on It 👀

Even the smartest replay parser has limits. Before you treat `dota2.ai` as an all-knowing Oracle, keep three practical caveats in mind:

- **No Fog-of-War Line-of-Sight Math:** It tracks where wards are placed and exact distances between heroes, but it does not compute per-hero fog-of-war vision yet (the codebase actually forbids the AI from making vision claims so it won't guess).
- **No Creep-Wave Equilibrium Tracking:** It sees last hits and gold sources, but exact lane-equilibrium positions are still an open roadmap feature.
- **Valve's ~14-Day Replay Window:** Valve deletes `.dem` files from its servers roughly two weeks after a match. For older matches, you'll need to feed it a local `.dem` file from your PC or settle for a macro-level OpenDota fallback review.

## 5. Security & Suspicious-Activity Check: Is `dota2.ai` Safe? 🛡️

![Security Audit Status](https://img.shields.io/badge/Steam%20Login-Not%20Required-16a34a?style=flat-square)
![VAC Risk](https://img.shields.io/badge/VAC%20Risk-Zero%20%28Post--Match%20Only%29-16a34a?style=flat-square)
![License](https://img.shields.io/badge/License-PolyForm%20Noncommercial%201.0.0-d97706?style=flat-square)

Whenever a third-party gaming tool asks for your Match ID or Steam ID, it is smart to put on your tin-foil hat and inspect the source code. After auditing the repository, **the verdict is clean**—it is a legitimate open-source engineering project, not a phishing trap or cheat tool. Still, here are the important technical details to know:

- **Zero Steam Login & Zero VAC Risk:** `dota2.ai` **never** asks you to sign in with Steam credentials or OpenID. It reads public match data and post-match `.dem` files outside the game client—no memory reading, no DLL injection, and zero risk of a VAC ban.
- **Privacy & Browser Storage:** Your personal tactical notes (`战术笔记`) are saved strictly in your browser's `localStorage`. On the hosted site, match traces and chat messages pass through Google Cloud Run and upstream LLM providers (DeepSeek/OpenAI), whereas running the DeepSeek Harness plugin keeps your traces and reviews locally on your disk.
- **No App-Level Login on the Public API:** As openly noted in `SECURITY.md`, the public backend relies on per-IP rate limits and global cost guards rather than user accounts. During peak hours, shared daily AI quotas on `dota2.ai` can fill up, falling back gracefully to deterministic stat cards.
- **Non-Commercial License (`PolyForm Noncommercial 1.0.0`):** While the source code is public and free for players to run or self-host personally, commercial use (like selling paid coaching tools or commercial bots built on top of it) is restricted without permission from the author.
- **Note for Self-Hosters:** The repo includes an optional `steam-retriever` service for querying the Steam Game Coordinator directly. If you ever self-host that module, always use a dedicated burner Steam account—never your main account with cosmetics.

## Conclusion: Test Your Next Rough Loss on It 🚀

If you are trying to break out of an MMR plateau, stop guessing why a 45-minute game slipped away. Grab the Match ID from your most frustrating recent loss, paste it into [`dota2.ai`](https://dota2.ai/) (or spin up the local [`@qianhaoq/dsh-dota2ai`](https://github.com/qianhaoq/dota2.ai) plugin if you play ten games a day), and let the replay trace tell you the uncomfortable truth about your BKB timings and objective conversions.

That's all for today, folks! Thanks for reading. I'll catch you in the next post.

> "In Dota, you can't control your four teammates—but you can always review your own replay."
>
> – Every Hard-Stuck Support Main
