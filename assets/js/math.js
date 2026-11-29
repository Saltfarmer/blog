/* Render math in posts with KaTeX, only on pages that contain a formula.
   Understands  $$...$$  \(...\)  \[...\]  and  $...$  (single $ only when the inside looks like TeX,
   so prices such as "$5 and $10" stay plain text). Written in BlogWriter as $...$ or with the Math button. */
(function () {
  'use strict';
  var area = document.querySelector('.page__content');
  if (!area) return;
  var RE = /\$\$([\s\S]+?)\$\$|\\\(([\s\S]+?)\\\)|\\\[([\s\S]+?)\\\]|(?<![\\$\w])\$(?!\s)([^$\n]+?)(?<!\s)\$(?![\w$])/g;
  function looksTex(t) { return /[\\^_{}=]/.test(t) || /^[A-Za-z]$/.test(t.trim()); }
  function skip(el) { return el.closest('pre, code, script, style, textarea, .katex, .math-skip'); }

  // quick check before downloading anything
  var text = area.textContent;
  RE.lastIndex = 0;
  var need = false, m;
  while ((m = RE.exec(text))) { if (m[4] === undefined || looksTex(m[4])) { need = true; break; } }
  if (!need) return;

  var V = '0.16.11', CDN = 'https://cdn.jsdelivr.net/npm/katex@' + V + '/dist/';
  var css = document.createElement('link'); css.rel = 'stylesheet'; css.href = CDN + 'katex.min.css'; css.crossOrigin = 'anonymous';
  document.head.appendChild(css);
  var js = document.createElement('script'); js.src = CDN + 'katex.min.js'; js.crossOrigin = 'anonymous'; js.onload = render;
  document.head.appendChild(js);

  function render() {
    var walker = document.createTreeWalker(area, NodeFilter.SHOW_TEXT, {
      acceptNode: function (n) { return skip(n.parentElement) ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT; }
    });
    var nodes = []; while (walker.nextNode()) nodes.push(walker.currentNode);
    nodes.forEach(function (n) {
      var txt = n.nodeValue, frag = document.createDocumentFragment(), pos = 0, any = false;
      txt.replace(RE, function (match, a, b, c, d, off) {
        var tex, display;
        if (a !== undefined) { tex = a; display = match.length === txt.trim().length; }   // $$...$$ alone = block
        else if (b !== undefined) { tex = b; display = match.length === txt.trim().length && n.parentNode.childNodes.length === 1; }   // kramdown turns a lone $$...$$ line into \(...\)
        else if (c !== undefined) { tex = c; display = true; }
        else if (looksTex(d)) { tex = d; display = false; }
        else return match;
        var span = document.createElement(display ? 'div' : 'span');
        span.className = display ? 'math-block' : 'math-inline';
        try { katex.render(tex.trim(), span, { displayMode: display, throwOnError: false, strict: false }); }
        catch (e) { span.textContent = match; }
        frag.appendChild(document.createTextNode(txt.slice(pos, off)));
        frag.appendChild(span);
        pos = off + match.length; any = true;
        return match;
      });
      if (!any) return;
      frag.appendChild(document.createTextNode(txt.slice(pos)));
      n.parentNode.replaceChild(frag, n);
    });
  }
})();
