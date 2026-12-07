/* Saltfarmer gate: living night sky, typing roles, tilt cards, latest blog post,
   arcade shelf, wandering Dudu, command bar (press /) and background music.
   No libraries. Respects prefers-reduced-motion. */
(function () {
  'use strict';
  var doc = document, win = window;
  var RM = win.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches;
  var TOUCH = win.matchMedia && matchMedia('(pointer: coarse)').matches;
  function $(id) { return doc.getElementById(id); }

  /* ================= time of day in Jakarta ================= */
  function jakarta() {
    var f = new Intl.DateTimeFormat('en-GB', { timeZone: 'Asia/Jakarta', hour: '2-digit', minute: '2-digit', hour12: false });
    var p = f.format(new Date()).split(':'), h = +p[0] % 24;
    var phase = h >= 5 && h < 7 ? 'dawn' : h >= 7 && h < 16 ? 'day' : h >= 16 && h < 19 ? 'dusk' : 'night';
    return { text: p[0] + ':' + p[1], h: h, phase: phase };
  }
  var ICON = { dawn: '🌅', day: '☀️', dusk: '🌇', night: '🌙' };
  var clock = $('clock');
  function tickClock() { var j = jakarta(); clock.textContent = ICON[j.phase] + ' ' + j.text + ' in Jakarta'; return j; }
  var now = tickClock();
  setInterval(function () { now = tickClock(); }, 20000);

  /* ================= sky ================= */
  var cv = $('sky'), ctx = cv.getContext('2d'), W = 0, H = 0, DPR = 1;
  var stars = [], shooters = [], sparks = [], ripples = [];
  var ptr = { x: -9999, y: -9999, on: false }, par = { x: 0, y: 0 };
  var SKY = {
    night: ['#020b1f', '#042A61', '#0a3d8f', 1],
    dawn: ['#0b1f45', '#3b3a8f', '#E8A271', 0.6],
    day: ['#0857C3', '#307FE2', '#9fd8f0', 0.35],
    dusk: ['#042A61', '#5D30E2', '#C37408', 0.75]
  };
  function resize() {
    DPR = Math.min(2, win.devicePixelRatio || 1); W = win.innerWidth; H = win.innerHeight;
    cv.width = W * DPR; cv.height = H * DPR; ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
    var n = Math.min(320, Math.round(W * H / 5200)); stars = [];
    for (var i = 0; i < n; i++) stars.push({ x: Math.random() * W, y: Math.random() * H, z: 0.25 + Math.random() * 0.75, r: Math.random() * 1.3 + 0.3, p: Math.random() * 6.28 });
    if (RM) draw(0);
  }
  function draw(t) {
    var s = SKY[now.phase], g = ctx.createLinearGradient(0, 0, 0, H);
    g.addColorStop(0, s[0]); g.addColorStop(0.62, s[1]); g.addColorStop(1, s[2]);
    ctx.fillStyle = g; ctx.fillRect(0, 0, W, H);
    // moon (or sun in the day)
    var small = W < 600, mx = (small ? W * 0.86 : W * 0.82) - par.x * 0.3, my = (small ? 96 : H * 0.2) - par.y * 0.3;
    if (now.phase === 'day') { ctx.fillStyle = 'rgba(255,236,170,.15)'; ctx.beginPath(); ctx.arc(mx, my, small ? 44 : 70, 0, 7); ctx.fill(); ctx.fillStyle = 'rgba(255,236,170,.9)'; ctx.beginPath(); ctx.arc(mx, my, small ? 22 : 34, 0, 7); ctx.fill(); }
    else { var hr = small ? 40 : 64, hg = ctx.createRadialGradient(mx, my, 0, mx, my, hr); hg.addColorStop(0, 'rgba(255,246,201,.16)'); hg.addColorStop(1, 'rgba(255,246,201,0)'); ctx.fillStyle = hg; ctx.beginPath(); ctx.arc(mx, my, hr, 0, 7); ctx.fill(); var mc = moon(small ? 18 : 26); ctx.drawImage(mc, mx - mc.width / 2, my - mc.height / 2); }
    // stars with parallax + twinkle
    var near = [];
    for (var i = 0; i < stars.length; i++) {
      var st = stars[i], x = st.x - par.x * st.z, y = st.y - par.y * st.z;
      var a = (0.55 + 0.45 * Math.sin(t / 900 * st.z + st.p)) * s[3];
      ctx.fillStyle = 'rgba(255,255,255,' + a.toFixed(3) + ')';
      ctx.beginPath(); ctx.arc(x, y, st.r * st.z + 0.2, 0, 7); ctx.fill();
      if (ptr.on) { var d = Math.hypot(x - ptr.x, y - ptr.y); if (d < 160) near.push([x, y, d]); }
    }
    // constellation: cursor to nearby stars, and nearby stars to each other
    if (near.length) {
      ctx.lineWidth = 1;
      near.sort(function (a, b) { return a[2] - b[2]; }); near = near.slice(0, 14);
      near.forEach(function (n, k) {
        ctx.strokeStyle = 'rgba(113,197,232,' + (0.55 * (1 - n[2] / 160)).toFixed(3) + ')';
        ctx.beginPath(); ctx.moveTo(ptr.x, ptr.y); ctx.lineTo(n[0], n[1]); ctx.stroke();
        for (var j = k + 1; j < near.length; j++) {
          var m = near[j], dd = Math.hypot(n[0] - m[0], n[1] - m[1]);
          if (dd < 90) { ctx.strokeStyle = 'rgba(214,239,251,' + (0.3 * (1 - dd / 90)).toFixed(3) + ')'; ctx.beginPath(); ctx.moveTo(n[0], n[1]); ctx.lineTo(m[0], m[1]); ctx.stroke(); }
        }
      });
      ctx.fillStyle = 'rgba(113,197,232,.9)'; ctx.beginPath(); ctx.arc(ptr.x, ptr.y, 2.4, 0, 7); ctx.fill();
    }
    // shooting stars
    shooters = shooters.filter(function (o) {
      o.life += 16; var k = o.life / o.max, x = o.x + o.vx * o.life, y = o.y + o.vy * o.life;
      var gr = ctx.createLinearGradient(x, y, x - o.vx * 180, y - o.vy * 180);
      gr.addColorStop(0, 'rgba(255,255,255,' + (1 - k) + ')'); gr.addColorStop(1, 'rgba(255,255,255,0)');
      ctx.strokeStyle = gr; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x - o.vx * 180, y - o.vy * 180); ctx.stroke();
      return o.life < o.max;
    });
    // click sparks and ripples
    ripples = ripples.filter(function (r) { r.r += 3; r.a -= 0.025; ctx.strokeStyle = 'rgba(113,197,232,' + Math.max(0, r.a) + ')'; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(r.x, r.y, r.r, 0, 7); ctx.stroke(); return r.a > 0; });
    sparks = sparks.filter(function (p) { p.x += p.vx; p.y += p.vy; p.vy += 0.06; p.a -= 0.02; ctx.fillStyle = 'rgba(' + p.c + ',' + Math.max(0, p.a) + ')'; ctx.fillRect(p.x - 1.5, p.y - 1.5, 3, 3); return p.a > 0; });
  }
  // crescent moon drawn once on its own canvas, so the cut-out is truly transparent
  var moonCache = {};
  function moon(r) {
    if (moonCache[r]) return moonCache[r];
    var c = doc.createElement('canvas'); c.width = c.height = r * 2 + 4; var g = c.getContext('2d');
    g.fillStyle = 'rgba(255,246,201,.95)'; g.beginPath(); g.arc(r + 2, r + 2, r, 0, 7); g.fill();
    g.globalCompositeOperation = 'destination-out'; g.beginPath(); g.arc(r + 2 + r * 0.42, r + 2 - r * 0.27, r * 0.88, 0, 7); g.fill();
    return (moonCache[r] = c);
  }
  function shoot(x, y) {
    var ang = 0.35 + Math.random() * 0.4, sp = 0.6 + Math.random() * 0.5;
    shooters.push({ x: x == null ? Math.random() * W * 0.7 : x, y: y == null ? Math.random() * H * 0.35 : y, vx: Math.cos(ang) * sp, vy: Math.sin(ang) * sp, life: 0, max: 900 });
  }
  function burst(x, y) {
    ripples.push({ x: x, y: y, r: 4, a: 0.8 });
    for (var i = 0; i < 18; i++) { var a = i / 18 * 6.28, v = 1.5 + Math.random() * 2.2; sparks.push({ x: x, y: y, vx: Math.cos(a) * v, vy: Math.sin(a) * v - 1, a: 1, c: i % 3 ? '214,239,251' : '255,211,107' }); }
  }
  win.addEventListener('resize', resize);
  win.addEventListener('pointermove', function (e) { ptr.x = e.clientX; ptr.y = e.clientY; ptr.on = true; });
  doc.addEventListener('pointerleave', function () { ptr.on = false; });
  win.addEventListener('blur', function () { ptr.on = false; });
  // a click on empty sky makes a little starburst (and sometimes a shooting star)
  doc.addEventListener('pointerdown', function (e) {
    if (e.target.closest('a, button, input, .walker, .sticker, .cmd-box')) return;
    burst(e.clientX, e.clientY); if (Math.random() < 0.4) shoot(e.clientX, e.clientY);
    if (TOUCH) { ptr.x = e.clientX; ptr.y = e.clientY; ptr.on = true; clearTimeout(burst.t); burst.t = setTimeout(function () { ptr.on = false; }, 1500); }
  });
  resize();
  if (!RM) {
    var nextShot = 2500;
    (function loop(t) {
      var tx = ptr.on ? (ptr.x - W / 2) / W * 30 : 0, ty = ptr.on ? (ptr.y - H / 2) / H * 20 : 0;
      par.x += (tx - par.x) * 0.05; par.y += (ty - par.y) * 0.05;
      if (t > nextShot) { shoot(); nextShot = t + 4000 + Math.random() * 6000; }
      draw(t); requestAnimationFrame(loop);
    })(0);
  }

  /* ================= typing roles ================= */
  var ROLES = ['a data analyst', 'a writer', 'a Dota player', 'a tiny-game maker', 'an auditor', 'a programmer'];
  var typed = $('typed');
  if (!RM) (function () {
    var i = 0, j = ROLES[0].length, del = true;
    setTimeout(function step() {
      var word = ROLES[i];
      if (del) { j--; if (j <= 0) { del = false; i = (i + 1) % ROLES.length; } }
      else { j++; if (j >= ROLES[i].length) { del = true; typed.textContent = ROLES[i]; return setTimeout(step, 1800); } }
      typed.textContent = ROLES[i].slice(0, Math.max(0, j)) || '​';
      setTimeout(step, del ? 35 : 75);
    }, 2200);
  })();

  /* ================= tilt cards ================= */
  if (!RM && !TOUCH) doc.querySelectorAll('[data-tilt]').forEach(function (c) {
    c.addEventListener('pointermove', function (e) {
      var r = c.getBoundingClientRect(), x = (e.clientX - r.left) / r.width, y = (e.clientY - r.top) / r.height;
      c.classList.add('tilting');
      c.style.setProperty('--ry', ((x - 0.5) * 18).toFixed(2) + 'deg'); c.style.setProperty('--rx', ((0.5 - y) * 18).toFixed(2) + 'deg');
      c.style.setProperty('--gx', (x * 100).toFixed(1) + '%'); c.style.setProperty('--gy', (y * 100).toFixed(1) + '%');
    });
    c.addEventListener('pointerleave', function () { c.classList.remove('tilting'); c.style.setProperty('--rx', '0deg'); c.style.setProperty('--ry', '0deg'); });
  });

  /* ================= latest blog posts (same-site RSS) ================= */
  var latest = $('latest'), ltitle = $('latest-title'), posts = [];
  fetch('/blog/feed.xml').then(function (r) { if (!r.ok) throw 0; return r.text(); }).then(function (xml) {
    var d = new DOMParser().parseFromString(xml, 'application/xml');
    posts = Array.prototype.slice.call(d.getElementsByTagName('entry'), 0, 3).map(function (e) {
      var l = e.getElementsByTagName('link')[0];
      return { title: (e.getElementsByTagName('title')[0] || {}).textContent || '', href: l ? l.getAttribute('href') : '/blog/' };
    }).filter(function (p) { return p.title; });
    if (!posts.length) return;
    var k = 0;
    function show() { ltitle.textContent = posts[k].title; latest.href = posts[k].href; }
    show(); latest.hidden = false;
    if (posts.length > 1 && !RM) setInterval(function () {
      ltitle.classList.add('out');
      setTimeout(function () { k = (k + 1) % posts.length; show(); ltitle.classList.remove('out'); }, 350);
    }, 5000);
  }).catch(function () {});

  /* ================= arcade shelf ================= */
  function strip(src, w, h, n, ms, scale) {
    return '<div class="spr" style="--w:' + Math.round(w * scale) + 'px;--h:' + Math.round(h * scale) + 'px;--n:' + n + ';--t:' + (n * ms / 1000) + 's;background-image:url(' + src + ')"></div>';
  }
  var GAMES = [
    { id: 'diner', name: 'Dinner Dudu', desc: 'Run Bubu’s warung tenda: seat, serve and bill before guests lose patience.', href: '/diner/', best: 'bw-arcade-diner', unit: 'coins', accent: '#C37408',
      art: strip('diner/sprites/bubu-cook.webp', 173, 170, 14, 110, 0.72) },
    { id: 'barista', name: 'Barista', desc: 'Brew Indonesian coffee to order, from warkop sachets to es kopi susu.', href: '/barista/', best: 'bw-arcade-barista', unit: 'pts', accent: '#E8A271',
      art: '<img class="float" src="barista/img/sprites/hot_cappuccino_reg.png" alt="" style="height:100px;width:auto">' },
    { id: 'copter', name: 'Bubu Copter', desc: 'Tap to keep Bubu’s little helicopter up and slip through the poles.', href: '/copter/', best: 'bw-arcade-copter', unit: 'pts', accent: '#71C5E8',
      art: '<div class="float">' + strip('copter/copter.webp', 139, 128, 9, 65, 0.8) + '</div>' },
    { id: 'lasthit', name: 'Last Hit Trainer', desc: 'A Dota-style mid lane: last hit, deny, pull aggro, out-farm the enemy.', href: '/lasthit/', best: 'bw-arcade-lasthit', unit: 'CS', accent: '#8fd3a8',
      art: '<div class="creep"><div class="hp"></div><div class="gold">+45</div><div class="body"></div></div>' },
    { id: 'bubu', name: 'Bubu Adventure', desc: 'A 3-level platformer: throw, kick, jump on Dudu monsters, beat the boss.', href: '/bubu/', best: '', accent: '#C30857',
      art: strip('bubu/sprites/walk.webp', 86, 118, 16, 45, 0.95) }
  ];
  function best(key) { try { return +localStorage.getItem(key) || 0; } catch (e) { return 0; } }
  $('shelf').innerHTML = GAMES.map(function (g) {
    var b = g.best ? best(g.best) : 0;
    return '<a class="game" href="' + g.href + '" style="--accent:' + g.accent + '">' +
      '<div class="game-art">' + g.art + '</div>' +
      '<div class="game-body"><b>' + g.name + '</b><small>' + g.desc + '</small>' +
      '<div class="game-foot"><span class="game-best">' + (b ? '🏆 ' + b + ' ' + g.unit : '') + '</span><span class="game-play">Play ▶</span></div></div></a>';
  }).join('');
  $('arcade-menu').addEventListener('click', function () { if (win.openSaltArcade) win.openSaltArcade(); });

  /* ================= Dudu wanders ================= */
  var SP = {
    r: { src: 'diner/sprites/dudu-side-r.webp', w: 106, h: 150, n: 6, ms: 110 },
    l: { src: 'diner/sprites/dudu-side-l.webp', w: 110, h: 150, n: 6, ms: 110 },
    idle: { src: 'diner/sprites/dudu-walk-front.webp', w: 113, h: 150, n: 8, ms: 110 },
    dance: { src: 'diner/sprites/dudu-dance.webp', w: 155, h: 150, n: 10, ms: 70 },
    clap: { src: 'diner/sprites/dudu-clap.webp', w: 127, h: 150, n: 12, ms: 90 }
  };
  var walker = $('walker'), dudu = $('dudu'), bubble = $('bubble');
  var DH = TOUCH || win.innerWidth < 600 ? 62 : 84;
  var dd = { x: 40, target: 300, mode: 'idle', until: 0, pose: '' };
  function pose(k, still) {
    var s = SP[k], sc = DH / s.h;
    if (dd.pose !== k + still) {
      dd.pose = k + still;
      dudu.style.cssText = '--w:' + Math.round(s.w * sc) + 'px;--h:' + DH + 'px;--n:' + s.n + ';--t:' + (s.n * s.ms / 1000) + 's;background-image:url(' + s.src + ')';
      dudu.classList.toggle('still', !!still);
    }
  }
  var TIPS = ['Halo! 👋', 'Press / for commands', 'Try Dinner Dudu 🍜', 'Bubu is cooking…', 'New post on the blog!', 'Click the sky ✨', 'Psst: ↑↑↓↓←→←→', 'Mau kopi? ☕'];
  function say(text, ms) {
    bubble.textContent = text; bubble.classList.add('on');
    clearTimeout(say.t); say.t = setTimeout(function () { bubble.classList.remove('on'); }, ms || 2200);
  }
  function poke() {
    dd.mode = Math.random() < 0.5 ? 'dance' : 'clap'; dd.until = performance.now() + 2400;
    say(TIPS[Math.floor(Math.random() * TIPS.length)], 2400);
    var r = walker.getBoundingClientRect(); burst(r.left + r.width / 2, r.top + 10);
  }
  walker.addEventListener('click', poke);
  walker.addEventListener('keydown', function (e) { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); poke(); } });
  if (RM) { pose('idle', true); walker.style.transform = 'translateX(40px)'; }
  else {
    var last = performance.now();
    pose('idle', true);
    (function walk(t) {
      var dt = Math.min(0.05, (t - last) / 1000); last = t;
      var maxX = Math.max(60, win.innerWidth - DH - 120);
      if (dd.mode === 'dance' || dd.mode === 'clap') { pose(dd.mode); if (t > dd.until) { dd.mode = 'idle'; dd.until = t + 1200; } }
      else if (dd.mode === 'idle') {
        pose('idle', true);
        if (t > dd.until) { dd.target = 40 + Math.random() * maxX; dd.mode = 'walk'; }
      } else {
        var dx = dd.target - dd.x, step = 70 * dt;
        if (Math.abs(dx) <= step) { dd.x = dd.target; dd.mode = 'idle'; dd.until = t + 1500 + Math.random() * 3500; if (Math.random() < 0.25) say(TIPS[Math.floor(Math.random() * TIPS.length)]); }
        else { dd.x += Math.sign(dx) * step; pose(dx > 0 ? 'r' : 'l'); }
      }
      walker.style.transform = 'translateX(' + dd.x.toFixed(1) + 'px)';
      requestAnimationFrame(walk);
    })(last);
  }

  /* ================= music ================= */
  var audio = $('hover-sound'), sbtn = $('sound-toggle'), sicon = sbtn.querySelector('i'), muted = false;
  try { muted = localStorage.getItem('gate-muted') === '1'; } catch (e) {}
  function paint() {
    sbtn.setAttribute('aria-pressed', String(!muted));
    sbtn.setAttribute('aria-label', muted ? 'Turn background music on' : 'Turn background music off');
    sicon.className = muted ? 'fa-solid fa-volume-xmark' : 'fa-solid fa-volume-high';
  }
  function playMusic() {
    if (muted) return;
    var p = audio.play();
    if (p && p.catch) p.catch(function () {
      var retry = function () { if (!muted) audio.play().catch(function () {}); };
      ['pointerdown', 'keydown', 'touchstart'].forEach(function (ev) { win.addEventListener(ev, retry, { once: true }); });
    });
  }
  function toggleMusic() {
    muted = !muted;
    try { localStorage.setItem('gate-muted', muted ? '1' : '0'); } catch (e) {}
    if (muted) audio.pause(); else audio.play().catch(function () {});
    paint();
  }
  sbtn.addEventListener('click', toggleMusic);
  doc.querySelectorAll('.card').forEach(function (c) { c.addEventListener('mouseenter', function () { if (!muted && audio.paused) audio.play().catch(function () {}); }); });
  paint(); playMusic();

  /* ================= command bar ================= */
  function go(url) { location.href = url; }
  function email() { var a = doc.querySelector('[data-contact="email"]'); if (a) a.click(); }
  var CMDS = [
    { k: 'blog', icon: 'fa-blog', hint: 'Read the blog', run: function () { go('https://saltfarmer.github.io/blog/'); } },
    { k: 'latest', icon: 'fa-newspaper', hint: 'Newest blog post', run: function () { go(posts[0] ? posts[0].href : '/blog/'); } },
    { k: 'micro', icon: 'fa-feather', hint: 'Micro Salt short notes', run: function () { go('https://saltfarmer.github.io/micro-salt/'); } },
    { k: 'arcade', icon: 'fa-gamepad', hint: 'Jump to the games', run: function () { close(); $('arcade').scrollIntoView({ behavior: RM ? 'auto' : 'smooth' }); } },
    { k: 'random game', icon: 'fa-dice', hint: 'Surprise me', run: function () { go(GAMES[Math.floor(Math.random() * GAMES.length)].href); } },
    { k: 'whoami', icon: 'fa-user-astronaut', hint: 'The longer story', run: function () { go('whoami/'); } },
    { k: 'cv', icon: 'fa-file', hint: 'Resume', run: function () { go('cv/'); } },
    { k: 'dota', icon: 'fa-shield-halved', hint: 'My OpenDota profile', run: function () { go('https://www.opendota.com/players/296360583'); } },
    { k: 'github', icon: 'fa-code-branch', hint: 'github.com/Saltfarmer', run: function () { go('https://github.com/Saltfarmer'); } },
    { k: 'linkedin', icon: 'fa-briefcase', hint: 'Connect on LinkedIn', run: function () { go('https://www.linkedin.com/in/gama-candra-tri-kartika-18b735106/'); } },
    { k: 'email', icon: 'fa-envelope', hint: 'Write me an email', run: function () { close(); email(); } },
    { k: 'music', icon: 'fa-music', hint: 'Music on / off', run: function () { close(); toggleMusic(); } },
    { k: 'stars', icon: 'fa-star', hint: 'Make it rain shooting stars', run: function () { close(); for (var i = 0; i < 12; i++) setTimeout(shoot, i * 160); } },
    { k: 'dudu', icon: 'fa-paw', hint: 'Make Dudu dance', run: function () { close(); poke(); } }
  ].concat(GAMES.map(function (g) {
    return { k: 'play ' + g.id, icon: 'fa-play', hint: g.name, run: function () { go(g.href); } };
  }));
  var cmd = $('cmd'), q = $('cmd-q'), list = $('cmd-list'), sel = 0, shown = [], lastFocus = null;
  function score(c, s) {
    if (!s) return 1;
    var hay = (c.k + ' ' + c.hint).toLowerCase();
    if (c.k.indexOf(s) === 0) return 3;
    if (hay.indexOf(s) >= 0) return 2;
    var i = 0; for (var j = 0; j < hay.length && i < s.length; j++) if (hay[j] === s[i]) i++;   // loose subsequence match
    return i === s.length ? 1 : 0;
  }
  function render() {
    var s = q.value.trim().toLowerCase();
    shown = CMDS.map(function (c) { return [c, score(c, s)]; }).filter(function (p) { return p[1]; })
      .sort(function (a, b) { return b[1] - a[1]; }).map(function (p) { return p[0]; });
    sel = Math.min(sel, Math.max(0, shown.length - 1));
    list.innerHTML = shown.length ? shown.map(function (c, i) {
      return '<li role="option" data-i="' + i + '" class="' + (i === sel ? 'on' : '') + '"><i class="fa-solid ' + c.icon + '" aria-hidden="true"></i><b>' + c.k + '</b><small>' + c.hint + '</small></li>';
    }).join('') : '<li class="empty">No command. Try <b>help</b>-ish words like blog, play, music.</li>';
  }
  function open() { lastFocus = doc.activeElement; cmd.hidden = false; q.value = ''; sel = 0; render(); q.focus(); }
  function close() { cmd.hidden = true; if (lastFocus && lastFocus.focus) lastFocus.focus(); }
  function run(i) { var c = shown[i]; if (c) c.run(); }
  $('cmd-open').addEventListener('click', open);
  q.addEventListener('input', function () { sel = 0; render(); });
  q.addEventListener('keydown', function (e) {
    if (e.key === 'ArrowDown') { e.preventDefault(); sel = (sel + 1) % Math.max(1, shown.length); render(); }
    else if (e.key === 'ArrowUp') { e.preventDefault(); sel = (sel - 1 + shown.length) % Math.max(1, shown.length); render(); }
    else if (e.key === 'Enter') { e.preventDefault(); run(sel); }
    else if (e.key === 'Escape') { close(); }
  });
  list.addEventListener('click', function (e) { var li = e.target.closest('li[data-i]'); if (li) run(+li.getAttribute('data-i')); });
  cmd.addEventListener('pointerdown', function (e) { if (e.target === cmd) close(); });
  doc.addEventListener('keydown', function (e) {
    var t = e.target, typing = t && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName));
    if (doc.querySelector('.arc-overlay[style*="flex"], .arc-overlay:not([style])')) return;   // the arcade overlay owns the keys
    if (!cmd.hidden) return;
    if ((e.key === '/' && !typing) || ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k')) { e.preventDefault(); open(); }
  });
})();
