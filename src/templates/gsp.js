/* libgsp scene viewer: rotatable SVG / WebGL views of one scene. No dependencies.
 * Projection and drawing rules mirror src/sources/Scene.cpp. */
(function () {
  'use strict';
  if (window.GSP) return;
  var W = 800, H = 500;
  var NS = 'http://www.w3.org/2000/svg';
  var probe = document.createElement('canvas').getContext('2d', { willReadFrequently: true });
  var cache = {};

  function cssVar(el, name) { return getComputedStyle(el).getPropertyValue(name).trim(); }

  function rgba(c, el) {
    var v = /^var\((--[\w-]+)\)$/.exec(c);
    if (v) c = cssVar(el, v[1]) || '#4b5563';
    if (!cache[c]) {
      probe.clearRect(0, 0, 1, 1); probe.fillStyle = '#000'; probe.fillStyle = c; probe.fillRect(0, 0, 1, 1);
      var d = probe.getImageData(0, 0, 1, 1).data;
      cache[c] = [d[0] / 255, d[1] / 255, d[2] / 255, d[3] / 255];
    }
    return cache[c];
  }
  // White text when it has more contrast than black text on this fill (same rule as gsp::Color::isDark).
  function ink(fill, el) {
    var c = rgba(fill, el).slice(0, 3).map(function (v) { return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); });
    var l = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    return 1.05 / (l + 0.05) > (l + 0.05) / 0.05 ? '#ffffff' : '#111827';
  }
  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return '&#' + c.charCodeAt(0) + ';'; }); }

  function rotate(p, az, el) {
    var a = az * Math.PI / 180, e = el * Math.PI / 180;
    var x = Math.cos(a) * p[0] - Math.sin(a) * p[1], y = Math.sin(a) * p[0] + Math.cos(a) * p[1];
    return [x, y * Math.sin(e) + p[2] * Math.cos(e), p[2] * Math.sin(e) - y * Math.cos(e)];
  }

  function planeCorners(d) {
    if (!d.nodes.length) return [];
    var lo = d.nodes[0].p.slice(), hi = lo.slice();
    d.nodes.forEach(function (n) { for (var i = 0; i < 2; i++) { lo[i] = Math.min(lo[i], n.p[i]); hi[i] = Math.max(hi[i], n.p[i]); } });
    var m = 0.08 * Math.max(hi[0] - lo[0], hi[1] - lo[1]);
    return [[lo[0] - m, lo[1] - m, 0], [hi[0] + m, lo[1] - m, 0], [hi[0] + m, hi[1] + m, 0], [lo[0] - m, hi[1] + m, 0]];
  }

  function fit(d, cam, keep) {
    var x0 = 0, x1 = 0, y0 = 0, y1 = 0;
    var pts = d.nodes.map(function (n) { return n.p; }).concat(d.stems.map(function (t) { return t.q; }));
    if (d.planar && cam.el <= 80) pts = pts.concat(planeCorners(d));
    pts.forEach(function (p) {
      var q = rotate(p, cam.az, cam.el);
      x0 = Math.min(x0, q[0]); x1 = Math.max(x1, q[0]); y0 = Math.min(y0, q[1]); y1 = Math.max(y1, q[1]);
    });
    var right = d.bar.length ? 70 : 0;
    if (!keep) cam.k = Math.min((W - 120 - right) / Math.max(x1 - x0, 1e-9), (H - 110) / Math.max(y1 - y0, 1e-9));
    cam.x = (x0 + x1) / 2; cam.y = (y0 + y1) / 2; cam.w = (W - right) / 2;
  }

  /* The scene as a flat, far-to-near list of 2D shapes: both backends draw this list. */
  function shapes(d, cam) {
    var out = [], top = cam.el > 80;
    function map(p) {
      var q = rotate(p, cam.az, cam.el);
      return [cam.w + (q[0] - cam.x) * cam.k, H / 2 - (q[1] - cam.y) * cam.k, q[2]];
    }
    if (d.planar && !top) out.push({ k: 'poly', p: planeCorners(d).map(map), c: 'var(--gsp-fg)', a: 0.05 });
    d.edges.forEach(function (e) { out.push({ k: 'line', a: map(e[0]), b: map(e[1]), c: 'var(--gsp-edge)', w: 2 }); });
    var items = [];
    d.nodes.forEach(function (n) {
      var q = map(n.p), fill = top && d.stems.length ? n.t : n.c;
      items.push({ z: q[2], s: [{ k: 'dot', p: q, r: n.r, c: fill, edge: true, tip: n.tip }].concat(n.s ? [{ k: 'text', p: q, s: n.s, f: fill, size: 14 }] : []) });
    });
    d.stems.forEach(function (t) {
      var a = map(t.p), b = map(t.q), dx = b[0] - a[0], dy = b[1] - a[1], len = Math.hypot(dx, dy);
      if (len < 2) return;
      var ux = dx / len, uy = dy / len, to = [b[0] + ux * t.r, b[1] + uy * t.r];
      var s = [{ k: 'line', a: [a[0] + ux * t.r, a[1] + uy * t.r], b: to, c: t.c, w: 3 }, { k: 'dot', p: to, r: 4, c: t.c }];
      if (t.s) s.push({ k: 'text', p: [to[0] + ux * 14, to[1] + uy * 14], s: t.s, c: t.c, size: 12 });
      items.push({ z: b[2] >= a[2] ? a[2] + 1e-6 : a[2] - 1e-6, s: s });
    });
    items.sort(function (a, b) { return a.z - b.z; }).forEach(function (i) { out.push.apply(out, i.s); });
    var n0 = d.nodes[0];
    if (d.bar.length && (!d.stems.length || top || (n0 && n0.c === n0.t))) {
      var x = W - 56, y = 130, h = 240, step = h / d.bar.length, max = Math.round(d.barMax * 1000) / 1000;
      d.bar.forEach(function (c, i) {
        var yy = y + h - (i + 1) * step;
        out.push({ k: 'poly', p: [[x, yy], [x + 12, yy], [x + 12, yy + step + 0.5], [x, yy + step + 0.5]], c: c, a: 1 });
      });
      out.push({ k: 'text', p: [x + 6, y - 12], s: '+' + max, c: 'var(--gsp-fg)', size: 11 });
      out.push({ k: 'text', p: [x + 6, y + h + 12], s: '-' + max, c: 'var(--gsp-fg)', size: 11 });
    }
    return out;
  }

  function toSvg(list, el) {
    return list.map(function (s) {
      if (s.k === 'line') return '<line x1="' + s.a[0] + '" y1="' + s.a[1] + '" x2="' + s.b[0] + '" y2="' + s.b[1] + '" stroke-linecap="round" stroke-width="' + s.w + '" style="stroke:' + esc(s.c) + '"/>';
      if (s.k === 'poly') return '<polygon points="' + s.p.map(function (p) { return p[0] + ',' + p[1]; }).join(' ') + '" style="fill:' + esc(s.c) + ';fill-opacity:' + s.a + '"/>';
      if (s.k === 'dot') return '<circle cx="' + s.p[0] + '" cy="' + s.p[1] + '" r="' + s.r + '"' + (s.edge ? ' stroke-width="1.2"' : '') + ' style="' + (s.edge ? 'stroke:var(--gsp-stroke);' : '') + 'fill:' + esc(s.c) + '">' + (s.tip ? '<title>' + esc(s.tip) + '</title>' : '') + '</circle>';
      return '<text x="' + s.p[0] + '" y="' + s.p[1] + '" dy="0.35em" text-anchor="middle" style="fill:' + (s.f ? ink(s.f, el) : esc(s.c)) + ';font-size:' + s.size + 'px;pointer-events:none">' + esc(s.s) + '</text>';
    }).join('');
  }

  function glView(canvas) {
    var gl = canvas.getContext('webgl', { antialias: true, preserveDrawingBuffer: true });
    if (!gl) return null;
    function shader(type, src) { var s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return s; }
    var prog = gl.createProgram();
    gl.attachShader(prog, shader(gl.VERTEX_SHADER, 'attribute vec2 p,u;attribute vec4 c;varying vec2 v;varying vec4 k;void main(){v=u;k=c;gl_Position=vec4(p.x/400.-1.,1.-p.y/250.,0,1);}'));
    gl.attachShader(prog, shader(gl.FRAGMENT_SHADER, 'precision mediump float;varying vec2 v;varying vec4 k;void main(){float a=k.a*(1.-smoothstep(.9,1.,length(v)));gl_FragColor=vec4(k.rgb*a,a);}'));
    gl.linkProgram(prog); gl.useProgram(prog);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    [['p', 2, 0], ['u', 2, 8], ['c', 4, 16]].forEach(function (a) {
      var i = gl.getAttribLocation(prog, a[0]);
      gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, a[1], gl.FLOAT, false, 32, a[2]);
    });
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    return function (list, el) {
      var v = [];
      function push(x, y, ux, uy, c) { v.push(x, y, ux, uy, c[0], c[1], c[2], c[3]); }
      function quad(p, u, c) { [0, 1, 2, 0, 2, 3].forEach(function (i) { push(p[i][0], p[i][1], u[i][0], u[i][1], c); }); }
      var flat = [[0, 0], [0, 0], [0, 0], [0, 0]], disc = [[-1, -1], [1, -1], [1, 1], [-1, 1]];
      function dot(p, r, c) { quad(disc.map(function (d) { return [p[0] + d[0] * r, p[1] + d[1] * r]; }), disc, c); }
      list.forEach(function (s) {
        if (s.k === 'poly') { var c = rgba(s.c, el); quad(s.p, flat, [c[0], c[1], c[2], s.a]); }
        else if (s.k === 'line') {
          var dx = s.b[0] - s.a[0], dy = s.b[1] - s.a[1], l = Math.hypot(dx, dy) || 1, nx = -dy / l * s.w / 2, ny = dx / l * s.w / 2;
          quad([[s.a[0] + nx, s.a[1] + ny], [s.b[0] + nx, s.b[1] + ny], [s.b[0] - nx, s.b[1] - ny], [s.a[0] - nx, s.a[1] - ny]], flat, rgba(s.c, el));
        } else if (s.k === 'dot') {
          if (s.edge) dot(s.p, s.r + 1.2, rgba('var(--gsp-stroke)', el));
          dot(s.p, s.r, rgba(s.c, el));
        }
      });
      gl.viewport(0, 0, canvas.width, canvas.height); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(v), gl.DYNAMIC_DRAW);
      gl.drawArrays(gl.TRIANGLES, 0, v.length / 8);
    };
  }

  function download(name, url) { var a = document.createElement('a'); a.download = name; a.href = url; a.click(); }

  function mount(root) {
    if (!root || root.gspMounted) return;
    root.gspMounted = true;
    var d = JSON.parse(root.querySelector('script[type="application/json"]').textContent);
    var mode = root.getAttribute('data-mode'), stage = root.querySelector('.gsp-stage');
    var cam = { az: d.az, el: d.el };
    fit(d, cam);

    var svg = stage.querySelector('svg');
    if (!svg) {
      svg = document.createElementNS(NS, 'svg');
      svg.setAttribute('viewBox', '0 0 800 500');
      svg.setAttribute('style', 'width:100%;height:100%;display:none;font-family:system-ui,sans-serif');
      stage.appendChild(svg);
    }
    var layer = svg.querySelector('g.gsp-scene-g') || svg.appendChild(document.createElementNS(NS, 'g'));
    layer.setAttribute('class', 'gsp-scene-g');

    var box = null, gl = null, over = null, draw2d = null, current = 'svg', list = [];
    function makeGl() {
      box = document.createElement('div');
      box.style.cssText = 'position:relative;width:100%;height:100%';
      var ratio = Math.max(window.devicePixelRatio || 1, 2);
      var cs = [0, 1].map(function () {
        var c = document.createElement('canvas');
        c.width = W * ratio; c.height = H * ratio;
        c.style.cssText = 'position:absolute;left:0;top:0;width:100%;height:100%;object-fit:contain';
        box.appendChild(c); return c;
      });
      gl = glView(cs[0]); over = cs[1];
      if (!gl) { box = null; return false; }
      draw2d = over.getContext('2d'); draw2d.setTransform(ratio, 0, 0, ratio, 0, 0);
      stage.appendChild(box); return true;
    }

    function render() {
      list = shapes(d, cam);
      if (current === 'svg') { layer.innerHTML = toSvg(list, svg); return; }
      gl(list, root);
      draw2d.clearRect(0, 0, W, H); draw2d.textAlign = 'center'; draw2d.textBaseline = 'middle';
      list.forEach(function (s) {
        if (s.k !== 'text') return;
        var c = s.f ? ink(s.f, root) : s.c;
        if (c.indexOf('var(') === 0) c = cssVar(root, c.slice(4, -1));
        draw2d.font = s.size + 'px system-ui, sans-serif'; draw2d.fillStyle = c; draw2d.fillText(s.s, s.p[0], s.p[1]);
      });
    }

    function use(name) {
      if (name === 'webgl' && !box && !makeGl()) { name = 'svg'; note.textContent = 'WebGL is not available'; }
      current = name;
      svg.style.display = name === 'svg' ? 'block' : 'none';
      if (box) box.style.display = name === 'webgl' ? 'block' : 'none';
      Object.keys(tabs).forEach(function (k) { tabs[k].style.fontWeight = k === name ? '700' : '400'; });
      if (save) save.textContent = name === 'svg' ? 'Save SVG' : 'Save PNG';
      render();
    }

    var ui = d.ui || {};
    var BTN = 'border:1px solid var(--gsp-btn-line);background:var(--gsp-btn-bg);color:var(--gsp-fg);border-radius:6px;padding:3px 9px;cursor:pointer';
    function button(parent, label, fn) {
      var b = document.createElement('button');
      b.type = 'button'; b.textContent = label; b.style.cssText = BTN; b.onclick = fn;
      parent.appendChild(b); return b;
    }
    function view(az, el) { cam.az = az; cam.el = el; fit(d, cam); render(); }
    function zoom(f) { cam.k *= f; render(); }
    function saveFile() {
      if (current === 'svg') {
        var copy = svg.cloneNode(true);
        copy.setAttribute('xmlns', NS);
        var vars = ['--gsp-fg', '--gsp-edge', '--gsp-stroke'].map(function (n) { return n + ':' + cssVar(root, n); }).join(';');
        copy.insertAdjacentHTML('afterbegin', '<style>svg{' + vars + '}</style><rect width="800" height="500" fill="' + (cssVar(root, '--gsp-bg') || '#fff') + '"/>');
        download('graph.svg', 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(new XMLSerializer().serializeToString(copy)));
        return;
      }
      var out = document.createElement('canvas');
      out.width = over.width; out.height = over.height;
      var c = out.getContext('2d');
      c.fillStyle = cssVar(root, '--gsp-bg') || '#ffffff'; c.fillRect(0, 0, out.width, out.height);
      c.drawImage(box.firstChild, 0, 0); c.drawImage(over, 0, 0);
      download('graph.png', out.toDataURL('image/png'));
    }

    // What this viewer can do. The toolbar lists only the tools whose capability is present, so a mode
    // that lacks one (say, no camera) simply gets no such buttons. ui.toolbar === 'off' removes the bar.
    var caps = { camera: true, zoom: true, save: true };
    var tools = [
      { cap: 'camera', label: 'Top', title: 'Top view', run: function () { view(0, 90); } },
      { cap: 'camera', label: 'Tilt', title: 'Tilted view', run: function () { view(-20, 35); } },
      { cap: 'zoom', label: '+', title: 'Zoom in', run: function () { zoom(1.25); } },
      { cap: 'zoom', label: '\u2212', title: 'Zoom out', run: function () { zoom(0.8); } },
      { cap: 'camera', label: 'Reset', title: 'Reset camera and zoom', run: function () { view(d.az, d.el); } },
      { cap: 'save', label: 'Save SVG', id: 'save', run: saveFile }
    ];
    var save = null;
    if (ui.toolbar !== 'off') {
      var bar = document.createElement('div');
      bar.style.cssText = 'display:flex;gap:6px;flex-wrap:wrap;justify-content:flex-end;font:12px system-ui,sans-serif;padding:4px';
      tools.forEach(function (t) {
        if (!caps[t.cap]) return;
        var b = button(bar, t.label, t.run);
        if (t.title) b.title = t.title;
        if (t.id === 'save') save = b;
      });
      root.insertBefore(bar, stage);
    }

    // Messages and the hybrid SVG/WebGL switch sit on the stage, outside the toolbar.
    stage.style.position = 'relative';
    var note = document.createElement('span');
    note.style.cssText = 'position:absolute;left:8px;bottom:6px;z-index:2;font:12px system-ui,sans-serif;opacity:.7';
    stage.appendChild(note);
    var tabs = {};
    if (mode === 'hybrid') {
      var sw = document.createElement('div');
      sw.style.cssText = 'position:absolute;left:8px;top:8px;z-index:2;display:flex;gap:4px;font:12px system-ui,sans-serif';
      tabs.svg = button(sw, 'SVG', function () { use('svg'); });
      tabs.webgl = button(sw, 'WebGL', function () { use('webgl'); });
      stage.appendChild(sw);
    }

    var drag = null;
    stage.style.cursor = 'grab'; stage.style.touchAction = 'none';
    stage.addEventListener('pointerdown', function (e) {
      if (e.target.closest && e.target.closest('button')) return;
      drag = [e.clientX, e.clientY]; stage.setPointerCapture(e.pointerId);
    });
    stage.addEventListener('pointerup', function () { drag = null; });
    stage.addEventListener('pointercancel', function () { drag = null; });
    stage.addEventListener('pointermove', function (e) {
      if (drag) {
        cam.az += (e.clientX - drag[0]) * 0.4;
        cam.el = Math.max(0, Math.min(90, cam.el + (e.clientY - drag[1]) * 0.4));
        drag = [e.clientX, e.clientY]; fit(d, cam, true); render(); return;
      }
      if (current !== 'webgl') return;
      var r = box.getBoundingClientRect(), k = Math.min(r.width / W, r.height / H);
      var x = (e.clientX - r.left - (r.width - W * k) / 2) / k, y = (e.clientY - r.top - (r.height - H * k) / 2) / k;
      var hit = list.filter(function (s) { return s.tip && Math.hypot(s.p[0] - x, s.p[1] - y) <= s.r; }).pop();
      stage.title = hit ? hit.tip : '';
    });
    stage.addEventListener('wheel', function (e) { e.preventDefault(); cam.k *= Math.exp(-e.deltaY * 0.001); render(); }, { passive: false });

    use(mode === 'webgl' ? 'webgl' : 'svg');
  }

  window.GSP = { mount: mount };
})();
