---
title: "Barista Browser Game: How I Built an Indonesian Coffee Sim"
lang: en
featured: true
excerpt: "How I built Barista, a free browser game about Indonesian coffee: parody sachets, a moka pot, 62 coffee facts and what my friends' playtest changed."
takeaways:
  - "Barista is a small HTML5 browser game where you make one Indonesian coffee order at a time, from a 5k sachet to an es kopi susu gula aren."
  - "Doing the research and a written plan before any code kept the scope small: no money, no upgrades, no syrups, just the drinks."
  - "Making my own sprites, music and sound effects removed most of the license headaches of free asset packs."
  - "One playtest with friends found six real problems in a day, and pouring precision was the biggest one."
  - "I built it together with an AI assistant, but every design decision went through me first."
header:
  teaser: /assets/images/teaser.webp
comments: true
share: true
categories:
  - Gaming
  - Journal
tags:
  - barista
  - browser game
  - indonesian coffee
  - html5
  - game development
---

Good evening everyone! Tonight I want to write about a small thing that ate most of my free time this week: **Barista**, a little barista browser game about Indonesian coffee that now lives in the arcade on my gate site. You get one customer, one handwritten order, and you have to make the drink right, from a 5k sachet in a *gelas belimbing* (the ridged warung glass) to an iced *kopi susu gula aren* in a large cup.

Not gonna lie, I thought this would be a weekend toy. It turned into research notes, a plan with a decisions log, 60 hand-drawn sprites, an original lofi loop, a playtest with friends and a v2. [TODO: one line on why you wanted a coffee game in the first place.]

As usual, since I need to record a lot of stuff so I can remember it properly, here is the whole journey, bit by bit. Please bear with me.

## 1. What Is the Barista Browser Game?

To put it simply: Barista is a free HTML5 game you play in the browser, mouse or touch, no install. A customer walks in, a note drops on the counter (in Indonesian, like *"Es kopi susu gula aren, Large, susu oat, gula sedikit"*), and you build the drink with taps: cup, base, water or milk, sugar, ice, stir, then **Sajikan** (serve). One shift is 8 customers.

Each ingredient is checked against the recipe with a ±10% tolerance on volume, so you get 3, 2, 1 or 0 stars. Three stars gives you a 2k tip. After every order you get a small coffee fact card, because I wanted people to learn *something* while they play (or at least pretend to).

![]({{site.baseurl}}/assets/images/screenshot-v1.webp)

You can play it here: [saltfarmer.github.io/barista](https://saltfarmer.github.io/barista/), or open it from the arcade on the [gate page](https://saltfarmer.github.io/) (click Bubu and Dudu).

## 2. Research Before Code (Yes, Really)

I did something a bit unusual for me: I did not start coding. I asked for research first, then a written plan, both in Markdown, and only then the prototype.

The research covered four things:

1. **Free assets and their licenses.** Coffee shop packs on itch.io, OpenGameArt icons, sound libraries like Freesound and BigSoundBank. Quite a lot of "free" packs say "check page" for the license, which is not very comforting.
2. **Sachet coffee in Indonesia.** In a 2024 survey of 1,005 people, Kapal Api was the favorite sachet at 45% ([GoodStats](https://data.goodstats.id/statistic/apa-kopi-sachet-favorit-orang-indonesia-GX92x)). In the 2026 Top Brand Index, Good Day leads instant coffee with 40.1% ([GoodStats](https://data.goodstats.id/statistic/top-brand-kopi-bubuk-instan-terpopuler-di-indonesia-2026-ada-favoritmu-BH4mU)) and Luwak White Koffie leads white coffee with 60.7% ([GoodStats](https://data.goodstats.id/statistic/top-5-brand-white-coffee-terpopuler-2026-ada-kesukaanmu-zc6mZ)).
3. **Recipes.** Shots, milk ratios and cup sizes for espresso, americano, cappuccino, latte, mocha and the rest.
4. **Real prices.** Most menu prices come from the 2026 Kopi Kenangan menu ([majoo](https://majoo.id/solusi/detail/menu-kopi-kenangan-2026-terbaru-harga-dan-varian-minuman)), with a few from Point Coffee and Fore, so a latte costs 19k regular and 24k large, like in real life.

**Extra Example:** It is like a data project at the office. If you open Python before you know what the business question is, you end up with a beautiful notebook that answers nothing. Writing the plan first felt slow, but it meant every later question had a place to go.

## 3. Design Choices I Had to Make

The plan had a decisions log, and I answered the questions one by one. The main ones:

- **Front view, not side view.** You stand behind the counter and the customer faces you.
- **Parody sachets, all 5k, hot or iced.** Kapal Api became **Fireships** (red), Luwak became **Lawak** (cream, and yes, *lawak* means joke), Liong Bulan became **Liong Moon** (sky blue), ABC became **XYZ** (brown) and Good Day became **Good Evening** (purple). I kept the colors so you can still recognise them at a glance.
- **A moka pot instead of an espresso machine.** It feels more like a small Indonesian cafe at home.
- **A short menu.** No cortado, no flat white. I added matcha latte and chocolate. Milk is full cream or oat only. No syrups, no toppings, no flavored lattes.
- **No money system between shifts.** The prices are shown in "k" (19k, 24k), but you don't save money or buy upgrades. It is a coffee game, not a business sim.
- **Indonesian language** for orders, notes and facts.
- **Lofi music at 10% volume**, so it stays in the background.
- **Credits are mandatory.** Every asset that isn't mine has a credit screen entry.

![]({{site.baseurl}}/assets/images/warkop-sprites.webp)

There was also one thing I dropped: a set of anime-style art that looked nice but had an unknown license. Pretty art with an unclear license is like a dashboard built on a table nobody owns. It works until someone asks where the data came from.

## 4. Making the Assets (Drawn in Code, Kinda)

The art ended up as a mix of styles, which I decided was fine:

- **Props** from the ODDBLOT Studios basic coffee shop pack, converted to WebP.
- **Characters** from Batareya's 64×64 portraits. One of the customer portraits became the barista.
- **A moka pot** cropped from toffeecraft's cafe items, and icons from Pixelandbeans' cozy cafe set (CC-BY).
- **60 warkop sprites drawn in Python with PIL**, because nothing free had the Indonesian bits: the *renceng* (strip of sachets hanging on a string), the thermos, the *gelas belimbing*, filled cups, emotes and steam.

The music was a small plot twist. The lofi tracks I wanted (from Rusted Studio) could not be downloaded in the build environment, so the loop was composed from scratch in numpy instead: 72 BPM, four chords (Fmaj7, Em7, Dm7, Cmaj7), plus synthesized sound effects for taps, pours and stars. The upside is that nobody else owns the music, so no license problem at all.

Fonts are Caveat and Patrick Hand for the handwritten notes (both under the SIL Open Font License) and Inter for the UI, same as the gate.

All assets together went from about 33 MB to about 1.6 MB after cropping and WebP/MP3 conversion. Not bad for a page that should load on mobile data.

## 5. The First Prototype

The first playable version had:

| Area | What it had |
| --- | --- |
| Tools | 14: cup picker (6 cups), moka pot, sachet picker, *kopi bubuk*, matcha, cokelat, recipe book, thermos, full cream, oat, sugar, gula aren, ice, stir |
| Order | Handwritten note, random customer, 150 seconds of patience |
| Scoring | Per ingredient, ±10% volume, 3/2/1/0 stars, 2k tip for 3 stars |
| Shift | 8 customers, best stars saved in the browser |
| Audio | Lofi loop at 10%, cafe ambience at 15%, 10 SFX, mute buttons |

It is plain JavaScript, no framework, no build step. The stage is 960×540 and just scales with CSS, the same way the other games on my gate work.

The testing was the part I liked most (data person, sorry). A bot played the game in headless Chrome: it read each order, made the drink from the recipe, and served it. 48 orders on the first build and 16 on the gate version, all 3 stars. It doesn't prove the game is *fun*, but it proves the recipes and the scoring agree with each other.

**Extra Example:** It is like writing a unit test for a SQL query. The test doesn't tell you if the dashboard is useful, only that the numbers aren't lying.

## 6. Plugging It Into My Gate Site

The game had to live in the same arcade as my other small games, the one that opens when you click the Bubu and Dudu images. That meant:

1. A new **☕ Barista** card in the arcade list, with the best score shown on it.
2. Cache-busting the arcade scripts (`?v=20261206`) so returning visitors actually see the new card.
3. Adding `/barista/` to the sitemap.
4. Saving the best score as a plain number. The first version saved it as JSON and the card showed 0 (a classic "it works on my machine" bug).

Since I commit and push myself, I only took the changed files as a zip with the folder structure kept, then pushed it. [TODO: anything that went wrong or surprised you when you pushed it live?]

![]({{site.baseurl}}/assets/images/arcade-card.webp)

## 7. What My Friends' Playtest Changed

Then some of my friends tried it, and well, they found things in one day that the bot never would. [TODO: who played, and one real quote or reaction from them.] Their feedback, and what changed in v2:

| Feedback | What changed |
| --- | --- |
| The recipe book is unclear (hot vs iced, regular vs large) | One table: drinks as rows, Panas/Es × Reguler/Large as columns, each cell with cup, amounts and price |
| Clicking and animation feel stiff | Tools bounce, ingredients fly into the cup, the cup shakes on a mistake, the customer slides in, stars pop one by one |
| No pouring animation | Tilted thermos or milk carton, a stream into the cup, the liquid level and color rising, a live ml readout, ice cubes in the glass |
| Pouring precisely is too hard | One tap = exactly 10 ml; hold = a steady flow after 0.3 seconds; marks every 50 ml |
| Needs a tutorial | The first 4 customers of a shift come with a recipe note pinned on the wall, steps tick off, the next tool glows, and there is no timer |
| Facts could be more interesting | 28 new facts, 62 in total: history, regions, word origins, caffeine, world coffee trivia |

![]({{site.baseurl}}/assets/images/v2-pouring-tutorial.webp)

The pouring one was the biggest. In v1 you held a button and milk came out at 100 ml per second. Getting 250 ml right within ±10% basically meant releasing the button at the right tenth of a second. In v2, three taps give exactly 30 ml, which sounds boring, but it means precision is now a choice and not luck.

**Extra Example:** It is like last-hitting creeps in Dota with a hero that has a weird attack animation. You can be good at the game and still miss, because the tool fights you. Fix the attack point and suddenly people feel skilled.

![]({{site.baseurl}}/assets/images/v2-recipe-book.webp)

## 8. How I Worked With AI on This

To be fair, I should say it plainly: I built Barista together with Claude, an AI assistant. It did the research, the plan document, the sprites in Python, the music, the code and the bot tests. I made the calls: the menu, the parody names, the prices, the art I kept or dropped, and what to fix after the playtest.

What worked for me:

- **Asking for Markdown research and a plan first**, then answering questions in batches (Q1, Q2, Q3…). It felt a bit like a sprint planning meeting with myself.
- **Telling it to keep asking me questions** when it had ideas, instead of deciding alone.
- **Real people playing it.** Bot tests checked the math; friends checked the feel.

[TODO: your honest take. Did it feel like your game? Anything you'd do yourself next time?]

## 9. What I'd Do Differently and What I Didn't Test

- **Playtest earlier.** The six biggest problems came from one afternoon with friends, after the prototype was already "done".
- **Pouring by tap from day one.** Hold-to-pour looked realistic but played badly.
- **Not tested on a real phone yet.** So far it was only tested in desktop Chrome. There is no portrait layout yet, and nobody has played a full shift on an actual phone.
- **Not tested on slow devices**, and the sprites aren't packed into sprite sheets yet.
- **The tutorial shows for the first 4 customers of every shift** right now. I'm still deciding if it should only show on your first shift. [TODO: decide]

## In Summary

- **Barista** is a small free browser game where you make one Indonesian coffee order at a time, with parody sachets, a moka pot and 62 coffee facts.
- Research and a written plan first kept the scope small and the decisions in one place.
- Drawing my own warkop sprites and making original music solved most license worries.
- One playtest with friends changed more than the bot tests did, especially pouring and the recipe book.
- It still needs a proper test on a real phone.

If you try it, please leave a comment with your best stars (like if there is anyone going to read my blog anyway). And if your friends make games, play them and tell them honestly what's annoying. That's the most useful thing you can give.

Credits: props by **ODDBLOT Studios**, portraits by **Batareya**, moka pot by **toffeecraft**, icons by **Pixelandbeans** (CC-BY 4.0), sound effects from **BigSoundBank**, fonts Caveat and Patrick Hand (SIL OFL) and Inter. Full list on the in-game Kredit screen.

That's all for today, folks! Thanks for reading. I'll catch you in the next post.

> Kopinya 1 ya bang
