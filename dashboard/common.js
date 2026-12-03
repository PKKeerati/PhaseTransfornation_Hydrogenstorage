// Shared JS for the Mg/MgH2 phase-transformation dashboard (22 Nov 2026). Inlined at <!--COMMON--> by common.py.
// window.PT = {html, css, Nav, Chart, smooth, decode, meta}
window.PT = (() => {
  const html = htm.bind(React.createElement);
  const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const col = (c) => (c && c.startsWith('--') ? css(c) : c);
  const meta = JSON.parse(document.getElementById('meta-json').textContent);
  const PAGES = [['./', 'Overview'], ['d1', 'D1 viewer'], ['runs', 'Size / H runs'], ['pressure', 'Pressure tests'], ['movie', 'MD movie a-h064'], ['movie-d', 'MD movie d-h064'], ['proposal', 'Proposal tracker'], ['zigzag', 'Zigzag H₀']];

  function Nav({here}) {
    const [, force] = React.useState(0);
    const flip = () => {
      const r = document.documentElement, dark = r.dataset.theme ? r.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
      r.dataset.theme = dark ? 'light' : 'dark';
      try { localStorage.setItem('pt-theme', r.dataset.theme); } catch (e) { /* storage blocked */ }
      force((x) => x + 1); window.dispatchEvent(new Event('pt-theme'));
    };
    return html`<nav><span class="brand">Mg / MgH₂ phase transformation</span>
      ${PAGES.map(([h, l]) => html`<a key=${h} href=${h} aria-current=${h === here ? 'page' : undefined}>${l}</a>`)}
      <span class="sp"></span><button class="b" onClick=${flip} aria-label="Toggle light or dark theme">◐ theme</button></nav>`;
  }
  try { const t = localStorage.getItem('pt-theme'); if (t) document.documentElement.dataset.theme = t; } catch (e) { /* ignore */ }

  // centred moving average, NaN-aware
  function smooth(y, w) {
    if (w <= 1) return y;
    const h = Math.floor(w / 2);
    return y.map((_, i) => { let s = 0, n = 0;
      for (let j = Math.max(0, i - h); j <= Math.min(y.length - 1, i + h); j++) if (y[j] != null && !isNaN(y[j])) { s += y[j]; n++; }
      return n ? s / n : null; });
  }

  function ticks(lo, hi, n = 5) {
    const span = hi - lo || 1, step0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= step0) || 10 * mag;
    const out = []; for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
    return out;
  }
  const fmt = (v) => (Math.abs(v) >= 1000 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(0) : Math.abs(v) >= 1 ? v.toFixed(1) : v.toFixed(2));

  // SVG line chart. series: [{name, color, y, x?, width?, dash?, opacity?}]; x: shared x; cursor: x value; onSeek(x)
  function Chart({title, x, series, cursor, onSeek, yLabel, xLabel, height = 170, band, ylim, legend = true}) {
    const ref = React.useRef(null);
    const W = 800, H = height, L = 52, R = 12, T = 8, B = xLabel ? 34 : 22;
    let xs = [], ys = [];
    for (const s of series) { const sx = s.x || x; s.y.forEach((v, i) => { if (v != null && !isNaN(v)) { ys.push(v); xs.push(sx[i]); } }); }
    const x0 = Math.min(...xs), x1 = Math.max(...xs);
    let [y0, y1] = ylim || [Math.min(...ys), Math.max(...ys)];
    if (!ylim) { const p = (y1 - y0) * 0.06 || 0.5; y0 -= p; y1 += p; }
    const X = (v) => L + (v - x0) / (x1 - x0 || 1) * (W - L - R), Y = (v) => T + (1 - (v - y0) / (y1 - y0 || 1)) * (H - T - B);
    const seek = (e) => {
      if (!onSeek) return; const r = ref.current.getBoundingClientRect();
      const v = x0 + ((e.clientX - r.left) / r.width * W - L) / (W - L - R) * (x1 - x0);
      onSeek(Math.max(x0, Math.min(x1, v)));
    };
    const path = (s) => { const sx = s.x || x; let d = '', pen = false;
      s.y.forEach((v, i) => { if (v == null || isNaN(v)) { pen = false; return; } d += (pen ? 'L' : 'M') + X(sx[i]).toFixed(1) + ' ' + Y(v).toFixed(1); pen = true; });
      return d; };
    return html`<div class=${'chart' + (onSeek ? ' seek' : '')}>
      ${title && html`<h3>${title}</h3>`}
      <svg ref=${ref} viewBox=${`0 0 ${W} ${H}`} role="img" aria-label=${title || yLabel || 'chart'}
        onPointerDown=${(e) => { e.currentTarget.setPointerCapture(e.pointerId); seek(e); }}
        onPointerMove=${(e) => { if (e.buttons) seek(e); }}>
        ${band && html`<rect x=${X(band[0])} y=${T} width=${X(band[1]) - X(band[0])} height=${H - T - B} fill="var(--band)"/>`}
        ${ticks(y0, y1, 4).map((v) => html`<g key=${'y' + v}><line x1=${L} x2=${W - R} y1=${Y(v)} y2=${Y(v)} stroke="var(--grid)"/>
          <text x=${L - 6} y=${Y(v) + 4} text-anchor="end">${fmt(v)}</text></g>`)}
        ${ticks(x0, x1, 8).map((v) => html`<text key=${'x' + v} x=${X(v)} y=${H - B + 14} text-anchor="middle">${fmt(v)}</text>`)}
        <line x1=${L} x2=${W - R} y1=${H - B} y2=${H - B} stroke="var(--line)"/>
        ${yLabel && html`<text x="12" y=${T + (H - T - B) / 2} transform=${`rotate(-90 12 ${T + (H - T - B) / 2})`} text-anchor="middle">${yLabel}</text>`}
        ${xLabel && html`<text x=${L + (W - L - R) / 2} y=${H - 3} text-anchor="middle">${xLabel}</text>`}
        ${series.map((s, k) => html`<path key=${k} d=${path(s)} fill="none" stroke=${col(s.color)} stroke-width=${s.width || 1.8}
          stroke-dasharray=${s.dash || ''} opacity=${s.opacity || 1} stroke-linejoin="round"/>`)}
        ${cursor != null && html`<line x1=${X(cursor)} x2=${X(cursor)} y1=${T} y2=${H - B} stroke="var(--fg)" stroke-width="1" opacity=".6"/>`}
      </svg>
      ${legend && html`<div class="legend">${series.filter((s) => s.name).map((s) => html`<span key=${s.name}><i class="ln" style=${{background: col(s.color), opacity: s.opacity || 1}}></i>${s.name}</span>`)}</div>`}
    </div>`;
  }

  // base64(gzip(bytes)) in <script id=data-NAME> -> typed array
  async function decode(name, Type) {
    const b64 = document.getElementById('data-' + name).textContent.trim();
    const bin = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
    const buf = await new Response(new Blob([bin]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
    return new Type(buf);
  }

  // 3Dmol helpers: orthorhombic box edges and atoms (H white, as in all the user's figures)
  function drawBox(v, L) {
    const [a, b, c] = L, P = (i, j, k) => ({x: i * a, y: j * b, z: k * c}), lc = css('--muted');
    const E = [[0,0,0,1,0,0],[0,1,0,1,1,0],[0,0,1,1,0,1],[0,1,1,1,1,1],[0,0,0,0,1,0],[1,0,0,1,1,0],[0,0,1,0,1,1],[1,0,1,1,1,1],[0,0,0,0,0,1],[1,0,0,1,0,1],[0,1,0,0,1,1],[1,1,0,1,1,1]];
    for (const e of E) v.addLine({start: P(e[0], e[1], e[2]), end: P(e[3], e[4], e[5]), color: lc, dashed: false});
  }
  function drawAtoms(v, atoms, opt = {}) {
    const mg = atoms.filter((a) => a.elem === 'Mg'), h = atoms.filter((a) => a.elem === 'H');
    const cf = (at) => at.properties.col;
    const add = (list, scale) => { if (!list.length) return; const m = v.addModel();
      m.addAtoms(list.map((a) => ({elem: a.elem, x: a.x, y: a.y, z: a.z, bonds: [], bondOrder: [], properties: {col: a.col}})));
      m.setStyle({}, {sphere: {scale, colorfunc: cf}}); };
    add(mg, opt.mgScale || 0.55); add(h, opt.hScale || 0.3);
  }
  function hWhite() { return document.documentElement.dataset.theme === 'dark' || (!document.documentElement.dataset.theme && matchMedia('(prefers-color-scheme: dark)').matches) ? '#f2f2f2' : '#ffffff'; }

  return {html, css, col, Nav, Chart, smooth, decode, meta, drawBox, drawAtoms, hWhite, fmt};
})();
