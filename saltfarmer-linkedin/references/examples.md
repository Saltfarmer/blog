# Past posts: what held them back, and rewrites

Candra's LinkedIn posts from late Nov to early Dec 2026, reviewed on 7 Dec 2026. Use these as the before/after pattern.

| Post | Hook strength | Main issues |
|---|---|---|
| SaltBlock | None: starts with "- Time blocking means…" | Bullet dump with no story; 2 links in the body; typos ("i dont wanted", "you own"); no question |
| Handling imbalanced data | **Strong**: a number + a twist | Link in the body; the image carries a "cr" logo (not his brand); no personal angle; no question |
| Tufa Labs tufazip | Good fact, buried | One dense paragraph, no line breaks; Pied Piper logos (copyrighted TV brand) as the image; link in the body |
| gc3k site | None: a link + "check it out . . ." | Zero context, so nobody knows why to click (90 impressions, 1 reaction) |

---

## 1. SaltBlock (Mode C: I built this) · 1,083 chars

```
I kept ending 10-hour office days with my 3 real priorities still untouched.

So I did what any data analyst with too much curiosity would do: read the research, tried paper templates, got annoyed, and built my own time-blocking app.

What I learned on the way:

1️⃣ Time blocking means giving every task a slot on your calendar, not just a spot on a to-do list.
2️⃣ The science is in its parts: a specific when-and-where plan, writing tasks down, and protecting focus from task switching.
3️⃣ The biggest trap is underestimating time. In one study, students estimated 33.9 days for their thesis. It took 55.5. Always leave buffers.

The app is called SaltBlock. It's free, has Indonesian holidays built in (yes, because it's for me), and syncs with your own Google Calendar and Dropbox, so your data never touches my server. (Honestly, I don't want that responsibility LOL.)

A to-do list tells you what to do. A calendar block tells you when. That's the whole trick.

How do you plan your day: to-do list, calendar blocks, or pure vibes?

#productivity #timeblocking #buildinpublic
```

First comment: `Try SaltBlock free: <app link> · The full story and the research behind it: <blog link>`
Visual: the SaltBlock teaser (already good) or a 20-second screen recording of dragging a task into a time block. Alt text: "SaltBlock app showing a day planned in time blocks next to a weekly timeline."

## 2. Handling imbalanced data (Mode A: blog → LinkedIn) · 873 chars

```
If 99% of your dataset is "normal", a model that predicts "normal" every time scores 99% accuracy… and catches zero anomalies.

In audit and fraud analytics, the cases you care about are almost always the rare ones. Accuracy hides that completely.

What actually works:

1️⃣ Judge the model with recall, precision, F1, MCC or PR-AUC, not accuracy.
2️⃣ Rebalance smartly: undersample the majority, or create synthetic minority samples with SMOTE / ADASYN.
3️⃣ Split for cross-validation before oversampling. Otherwise synthetic copies leak into your test folds and the scores lie.
4️⃣ Try balanced ensembles: train many models, each on the whole minority class plus a different chunk of the majority.

Number 3 is the sneaky one: the scores look amazing, and they're wrong.

Which metric do you trust when accuracy lies to you?

#datascience #machinelearning #imbalanceddata
```

First comment: `Full guide with Python code and a free notebook: <blog link>`
Visual: an 8-slide carousel (1 point per slide) in his own style instead of the "cr"-branded image. Alt text: "Carousel: four ways to handle a 99 to 1 imbalanced dataset."

## 3. Tufa Labs tufazip (Mode B: repost/news) · 862 chars

```
A Transformer just compressed 1 GB of Wikipedia into 105 MB, losslessly.

Decompressing it takes two NVIDIA B200 GPUs and about 7.5 days. 😅

If you watched Silicon Valley, this is the closest thing to Pied Piper I've seen. Here's how Tufa Labs' tufazip works, in plain words:

→ It doesn't ship hundreds of MB of model weights. It starts from a tiny 4.33 MB quantized prior.
→ The model trains itself while compressing, and trains in exactly the same way again while decompressing, so both sides predict the same next byte.
→ Better predictions mean fewer bits per byte: about a 9.5x ratio on enwik9.

Is it practical? Not at all. For everyday data work, zstd or Parquet still wins.

But it's a beautiful reminder that compression is just prediction in disguise.

Would you trade 7 days of GPU time for a 9.5x smaller file?

#ai #datacompression #machinelearning
```

First comment: `My breakdown with the numbers: <blog link> · Original write-up by Tufa Labs: <their link>`
Visual: the post's own teaser (title card) or a simple bar chart "1 GB → 105 MB". No Pied Piper logos (copyrighted TV brand). Alt text: "Bar chart: 1 GB of Wikipedia compressed to 105 MB by tufazip."

## 4. gc3k site (Mode C: I built this) · 704 chars

```
I turned my boring personal homepage into a tiny night sky you can play with.

No frameworks, no libraries, just one HTML page and a lot of evenings:

✨ The stars connect to your cursor, and the sky follows Jakarta time: dawn, day, dusk, night.
🎮 An arcade of 5 small games I built: a warung time-management game, a Dota last-hit trainer, a barista game and more.
⌨️ Press / for a command bar, like a code editor.

And yes, Dudu walks around the bottom of the screen. Click him. (Bubu rides by on a scooter too.)

Side projects like this are how I learn front-end without the pressure of "real" work.

What's the most fun thing you've built just for yourself?

#buildinpublic #webdevelopment #sideproject
```

First comment: `Play with it here: https://saltfarmer.github.io/`
Visual: a 20-second screen recording (cursor drawing constellations → arcade shelf → command bar). Alt text: "Screen recording of saltfarmer.github.io: interactive night sky, arcade shelf and command bar."
