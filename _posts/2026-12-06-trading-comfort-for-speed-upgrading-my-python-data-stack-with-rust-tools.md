---
title: "Trading Comfort for Speed: Upgrading My Python & Data Stack with Rust Tools"
lang: en
excerpt: "I love VS Code and pandas, yet I kept wondering how much faster my daily data workflow could feel. Here is my new Rust-powered exploration stack starting with Zed."
takeaways:
  - "Switching to Zed, uv, and ruff removes daily editor lag and virtual environment friction without breaking existing Python habits."
  - "Replacing single-threaded bottlenecks with Polars, rustpy-xlsxwriter, scandir-rs, and Numba unlocks massive speedups on large datasets."
  - "Pairing Altair with VegaFusion lets you visualize millions of rows smoothly right inside Zed's built-in Jupyter REPL."
header:
  teaser: /assets/images/teasers_zed.jpg
comments: true
share: true
categories:
  - Data Science
  - Developer Tools
  - Journal
tags:
  - zed
  - polars
  - python
  - rust
  - productivity
---

Good evening everyone! Tonight in my free time, I was digging into how much of the Python and developer ecosystem has quietly been rewritten in Rust—and realizing that while my current daily setup works, it definitely has room to breathe faster.

Right now, my muscle memory lives comfortably inside **VS Code** and **`pandas`**, surrounded by familiar classics like `numpy`, `xlsxwriter`, `os`, `seaborn`, and `plotly`. They get the job done. Still, whenever a large Excel export drags, a `pandas` aggregation eats half my RAM, or an Electron window stutters on startup, I catch myself wondering: *what if I swapped the heaviest parts of my workflow for modern, Rust-powered alternatives?*

Since I need to record a lot of stuff so I can remember it properly (and keep myself accountable to actually test them!), here are the **8 tools and libraries** on my radar—starting right from my code editor.

---

## 1. Zed: Leaving Electron Bloat Behind ⚡

![](https://zed.dev/img/home/og.webp)

I already have **Zed** installed, but still only to check the notes and markdown while contemplating a full jump. Written from scratch in Rust with a custom GPU-rendered UI, Zed strips away the sluggishness of Electron editors. Typing feels instant, memory stays around ~140 MB, and its built-in ZeroMQ Jupyter REPL runs `# %%` Python cells directly inline without spinning up a browser tab

---

## 2. `uv` & `ruff`: Fixing Python's Daily Friction 🛠️

![]({{site.baseurl}}/assets/images/uv_ruff.jpg)![]({{site.baseurl}}/assets/images/uv_ruff.jpg)

Before touching a single DataFrame, setting up environments and formatting scripts used to be a slow ritual with `pip`, `venv`, `Flake8`, and `Black`. Both **`uv`** and **`ruff`** replace those Python tools with static Rust binaries that run 10x to 100x faster.

> "uv unpacks each package version once into a central global cache and links it into your virtual environment using filesystem hardlinks—creating a new environment in milliseconds."
>
> – Project Notes on Modern Python Tooling

In practice, this means I can spin up a fresh environment with `uv add polars` in less than a second, while **`ruff`** sits natively inside Zed to sort imports, catch `pandas` anti-patterns, and format my code every time I hit `Ctrl+S`.

## 3. Polars: Rethinking `pandas` with Multi-Threaded Arrow 🐻‍❄️

![]({{site.baseurl}}/assets/images/polars_pandas.jpg)![]({{site.baseurl}}/assets/images/polars_pandas.jpg)

Like Zed, **Polars** is already sitting in my toolkit while I gradually break my `pandas` habits. Built on Apache Arrow in Rust, Polars executes queries across all CPU cores with lazy optimization—filtering columns and rows *before* crunching numbers.

The thing is i need to practice Polars more than ever. I did even has a project that running in `pandas` for 100 minutes. But when i rework it again using `parquet` instead of `csv` output and using `polars` instead, I got only FREAKING 3 minutes only !!!

**Extra Example:** If `pandas` reads an entire warehouse inventory ledger just to count three items, Polars checks the index label on the aisle first and only pulls the exact boxes you asked for.

---

## 4. Faster I/O & Compute: `scandir-rs`, `rustpy-xlsxwriter`, and `numba` 🚀

Once the main DataFrame engine is fast, the surrounding utility scripts suddenly become the new bottleneck. To keep the rest of my pipeline from dragging, I added three focused upgrades to my list:

- **`scandir-rs` (Replacing `os.walk`):** Parallelizes directory traversal in Rust so scanning thousands of nested log folders or daily exports runs up to 20x faster.
- **`rustpy-xlsxwriter` (Replacing `xlsxwriter`):** Rewrites the classic Excel writer in Rust, delivering 6.5x to 9x faster `.xlsx` generation with a constant-memory mode for huge reports.
- **`numba` (Accelerating `numpy`):** Whenever I cannot avoid custom numerical loops, slapping an `@njit` decorator compiles the function straight to LLVM machine code.

---

## 5. `Altair` + `VegaFusion`: Plotting Without Browser Lag 📊

`seaborn` and `plotly` have served me well, yet plotting hundreds of thousands of points quickly bogs down memory or freezes notebook tabs. Pairing **Altair** (Polars' native plotting backend) with **`VegaFusion`** pushes heavy data binning and aggregation down into a Rust engine before rendering, keeping charts snappy even inside Zed's inline output blocks.

---

## Conclusion: Start Small, Benchmark Everything

You do not need to rewrite every working script overnight just because a shiny Rust alternative exists. My plan is simple: keep VS Code and `pandas` around as my safety net, initialize my next analysis project in **Zed** with **`uv`** and **`ruff`**, and benchmark **Polars** and **`rustpy-xlsxwriter`** side-by-side on a real dataset this week.

That's all for today, folks! Thanks for reading. I'll catch you in the next post.

> "Don't throw away tools that pay the bills—just keep a faster engine in the garage and take it for a spin when the road opens up."
>
> – Self-Reminder Before Refactoring Everything
