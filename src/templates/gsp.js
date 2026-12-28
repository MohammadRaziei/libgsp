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

  // A stem along the z axis is a billboard: it stands upright on the screen at any camera angle and only perspective
  // changes its length. Returns that signed length, or null for a stem with a direction of its own.
  function upright(t) {
    var x = t.q[0] - t.p[0], y = t.q[1] - t.p[1], z = t.q[2] - t.p[2];
    return Math.abs(z) >= 0.999 * Math.hypot(x, y, z) ? z : null;
  }

  function planeCorners(d) {
    if (!d.nodes.length) return [];
    var lo = d.nodes[0].p.slice(), hi = lo.slice();
    d.nodes.forEach(function (n) { for (var i = 0; i < 2; i++) { lo[i] = Math.min(lo[i], n.p[i]); hi[i] = Math.max(hi[i], n.p[i]); } });
    var m = 0.08 * Math.max(hi[0] - lo[0], hi[1] - lo[1]);
    return [[lo[0] - m, lo[1] - m, 0], [hi[0] + m, lo[1] - m, 0], [hi[0] + m, hi[1] + m, 0], [lo[0] - m, hi[1] + m, 0]];
  }

  // The pivot (the middle of the graph, the origin after Scene centres the data) stays at the screen centre,
  // so rotating turns the graph about its own middle instead of re-centring on the rotated bounding box.
  // a window listener that goes away with its element (live updates replace elements)
  function onWindow(el, type, fn) {
    function handler(e) {
      if (!el.isConnected) { window.removeEventListener(type, handler); return; }
      fn(e);
    }
    window.addEventListener(type, handler);
  }

  function fit(d, cam, keep) {
    var ex = 1e-9, ey = 1e-9;  // furthest reach from the pivot, per screen axis
    var pts = d.nodes.map(function (n) { return n.p; }).concat(d.stems.filter(function (t) { return upright(t) == null; }).map(function (t) { return t.q; }));
    if (d.planar && cam.el <= 80) pts = pts.concat(planeCorners(d));
    if (!keep) {  // the camera distance follows the size of the data, so it stays put while rotating
      var R = 1e-9;
      pts.forEach(function (p) { R = Math.max(R, Math.hypot(p[0], p[1], p[2])); });
      cam.dist = 4 * R;
      cam.zoom = d.zoom;
    }
    // one scale that holds the graph at every camera angle: rotating then never clips it and never changes its size
    for (var az = 0; az < 360 && !keep; az += 15) {
      for (var el = 0; el <= 90; el += 15) {
        var eye = { dist: cam.dist };
        pts.forEach(function (p) {
          var q = rotate(p, az, el), s = persp(q, eye);
          ex = Math.max(ex, Math.abs(q[0]) * s); ey = Math.max(ey, Math.abs(q[1]) * s);
        });
        d.stems.forEach(function (t) {  // room for the tips of the upright stems
          var h = upright(t);
          if (h == null) return;
          var q = rotate(t.p, az, el);
          ey = Math.max(ey, Math.abs((q[1] + h) * persp(q, eye)));
        });
      }
    }
    var right = d.bar.length ? 70 : 0;
    if (!keep) cam.k = Math.min((W - 60 - right) / (2 * ex), (H - 50) / (2 * ey));
    cam.x = 0; cam.y = 0; cam.w = (W - right) / 2;
  }

  // Perspective: the camera looks at the pivot from the distance cam.dist; nearer things (larger depth) look bigger.
  // Zooming moves the camera towards the pivot, so everything grows and the perspective gets stronger. The camera stops
  // before it would enter the graph (MAX_DOLLY); zooming further only magnifies.
  var MAX_DOLLY = 2.8;
  function persp(q, cam) {
    var z = cam.zoom || 1, D = cam.dist / Math.min(z, MAX_DOLLY);
    return z * D / Math.max(D - q[2], 0.25 * D);
  }

  /* The scene as a flat, far-to-near list of 2D shapes: both backends draw this list. */
  var style;  // how a scene looks; defined once, in Scene.cpp, and read from the scene JSON
  function shapes(d, cam) {
    style = d.style;
    var out = [];
    function map(p) {
      var q = rotate(p, cam.az, cam.el), s = persp(q, cam);
      return [cam.w + (q[0] * s - cam.x) * cam.k, H / 2 - (q[1] * s - cam.y) * cam.k, q[2], s];
    }
    // the plane under the stems; without stems it fades out towards the top view
    var shade = style.plane * (d.stems.length ? 1 : Math.min(1, (90 - cam.el) / 30));
    if (d.planar && shade > 0) out.push({ k: 'poly', p: planeCorners(d).map(map), c: 'var(--gsp-fg)', a: shade });
    if (d.planar && shade > 0 && d.nodes.length) {
      var pc = planeCorners(d), x0 = pc[0][0], y0 = pc[0][1], x1 = pc[2][0], y1 = pc[2][1];
      var step = Math.max(x1 - x0, y1 - y0) / style.grid, op = style.gridOpacity * shade / style.plane;
      var seg = function (p, q) { var a = map(p), b = map(q); out.push({ k: 'line', a: a, b: b, c: 'var(--gsp-fg)', w: a[3] * 0.5 + b[3] * 0.5, o: op }); };
      if (step > 0) {
        for (var i = Math.ceil(x0 / step); i * step <= x1; i++) seg([i * step, y0, 0], [i * step, y1, 0]);
        for (var j = Math.ceil(y0 / step); j * step <= y1; j++) seg([x0, j * step, 0], [x1, j * step, 0]);
      }
    }
    function shown(l) { return !(d.hidden && d.hidden[l]); }
    // the focused node (clicked, else hovered): its edges are drawn last and strong, the rest fades
    var f = d.pinned != null ? d.pinned : d.hover, near = {}, items = [];
    if (f != null && !shown(d.nodes[f].l)) f = null;
    if (f != null) near[f] = true;
    function plus(p, q, k) { return [p[0] + q[0] * k, p[1] + q[1] * k, p[2] + q[2] * k]; }
    function unit(v) { var l = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0] / l, v[1] / l, v[2] / l]; }
    function across(u) {  // a unit vector perpendicular to u, in the graph plane if possible
      return unit(Math.hypot(u[0], u[1]) > 1e-6 ? [u[1], -u[0], 0] : [0, u[2], -u[1]]);
    }
    // The arrow head is a solid cone in the scene, so it turns, foreshortens and shades like everything else.
    function addCone(base, tip, radius, colour, alpha) {
      var u = unit(plus(tip, base, -1)), e1 = across(u), N = 14, faces = [];
      var e2 = [u[1] * e1[2] - u[2] * e1[1], u[2] * e1[0] - u[0] * e1[2], u[0] * e1[1] - u[1] * e1[0]];
      var h = Math.hypot(tip[0] - base[0], tip[1] - base[1], tip[2] - base[2]);
      function radial(a) { return plus(plus([0, 0, 0], e1, Math.cos(a)), e2, Math.sin(a)); }
      function face(a, b, c, normal) {
        var pa = map(a), pb = map(b), pc = map(c), n = unit(rotate(normal, cam.az, cam.el));
        var lit = Math.max(0, -0.5 * n[0] + 0.6 * n[1] + 0.62 * n[2]), p = [pa, pb, pc, pa];
        var s = [{ k: 'poly', p: p, c: colour, a: alpha }, { k: 'poly', p: p, c: '#000000', a: 0.55 * (1 - Math.min(1, lit)) * alpha }];
        if (lit > 0.7) s.push({ k: 'poly', p: p, c: '#ffffff', a: 0.45 * Math.pow(lit, 6) * alpha });
        faces.push({ z: (pa[2] + pb[2] + pc[2]) / 3, s: s });
      }
      for (var i = 0; i < N; i++) {
        var a0 = 2 * Math.PI * i / N, a1 = 2 * Math.PI * (i + 1) / N, m = radial((a0 + a1) / 2);
        var p0 = plus(base, radial(a0), radius), p1 = plus(base, radial(a1), radius);
        face(tip, p0, p1, plus(plus([0, 0, 0], m, h), u, radius));
        face(base, p1, p0, [-u[0], -u[1], -u[2]]);
      }
      faces.sort(function (a, b) { return a.z - b.z; });
      items.push({ z: map(plus(base, u, h / 2))[2] + 1e-6, s: faces.reduce(function (all, x) { return all.concat(x.s); }, []) });
    }
    // An edge is cut into pieces that are depth sorted with the stems and the nodes. It runs from surface to surface
    // of its balls; u->v and v->u run side by side.
    var PIECES = 16;
    // Lookups are indexed once per drawing, so that no edge, node or stem has to search the whole list.
    var arcs = new Set(), links = new Map();  // "from,to" pairs; node -> its edges that are not self loops
    d.edges.forEach(function (o) {
      arcs.add(o[3] + ',' + o[4]);
      if (o[3] === o[4]) return;
      [o[3], o[4]].forEach(function (i) { if (!links.has(i)) links.set(i, []); links.get(i).push(o); });
    });
    function addLoop(e, line) {  // a self loop: it leaves the ball and returns, away from the node's other edges
      var id = e[3], c = d.nodes[id].p, R = d.nodes[id].r / cam.k, sum = [0, 0, 0];
      (links.get(id) || []).forEach(function (o) {
        var w = unit(plus(o[3] === id ? o[1] : o[0], c, -1));
        sum = plus(sum, [w[0], w[1], 0], 1);
      });
      var u = Math.hypot(sum[0], sum[1]) > 1e-6 ? unit([-sum[0], -sum[1], 0]) : [0, 1, 0], n = across(u);
      function out(side, k) { return plus(c, unit(plus(u, n, side * 0.75)), k * R); }
      var p0 = out(1, 1), p1 = out(1, 4.2), p2 = out(-1, 4.2), p3 = out(-1, 1);
      function at(t) {
        var m = 1 - t;
        return [0, 1, 2].map(function (i) { return m * m * m * p0[i] + 3 * m * m * t * p1[i] + 3 * m * t * t * p2[i] + t * t * t * p3[i]; });
      }
      var end = 1;
      if (e[5]) {  // the arrow head sits where the loop comes back
        var h = 0.75 * R;
        while (end > 0.5 && Math.hypot.apply(null, plus(at(end), p3, -1)) < h) end -= 0.01;
        addCone(at(end), p3, 0.43 * h, line.c, line.o != null ? line.o : 1);
      }
      for (var i = 0; i < 2 * PIECES; i++) {
        var a = map(at(end * i / (2 * PIECES))), b = map(at(end * (i + 1) / (2 * PIECES)));
        items.push({ z: (a[2] + b[2]) / 2, s: [{ k: 'line', a: a, b: b, c: line.c, w: line.w * (a[3] + b[3]) / 2, o: line.o }] });
      }
    }
    function addEdge(e, line) {
      if (e[3] >= 0 && e[3] === e[4]) return addLoop(e, line);
      var v = plus(e[1], e[0], -1), len = Math.hypot(v[0], v[1], v[2]);
      if (!len) return;
      var u = unit(v), r0 = e[3] >= 0 ? d.nodes[e[3]].r / cam.k : 0, r1 = e[4] >= 0 ? d.nodes[e[4]].r / cam.k : 0;
      var twin = e[5] && arcs.has(e[4] + ',' + e[3]);
      var side = twin ? 0.45 * Math.min(r0, r1) : 0, off = across(u);
      var p = plus(e[0], off, side), q = plus(e[1], off, side);
      var t0 = Math.sqrt(Math.max(0, r0 * r0 - side * side)), t1 = Math.sqrt(Math.max(0, r1 * r1 - side * side));
      if (len > t0 + t1) { p = plus(p, u, t0); q = plus(q, u, -t1); }
      if (e[5] && e[4] >= 0) {
        var h = Math.min(0.875 * r1, 0.45 * Math.max(0, len - t0 - t1)), tip = q;
        q = plus(tip, u, -h);
        if (h > 0) addCone(q, tip, 0.43 * h, line.c, line.o != null ? line.o : 1);
      }
      var w = plus(q, p, -1);
      for (var i = 0; i < PIECES; i++) {
        var a = map(plus(p, w, i / PIECES)), b = map(plus(p, w, (i + 1) / PIECES));
        items.push({ z: (a[2] + b[2]) / 2, s: [{ k: 'line', a: a, b: b, c: line.c, w: line.w * (a[3] + b[3]) / 2, o: line.o }] });
      }
    }
    var thin = Math.max(0.25, Math.min(1, Math.sqrt(200 / Math.max(1, d.edges.length))));  // many edges: translucent
    d.edges.forEach(function (e) {
      if (!shown(e[2])) return;
      var line = { c: 'var(--gsp-edge)', w: e[6] || 2, o: thin };
      if (f != null && (e[3] === f || e[4] === f)) {
        near[e[3]] = near[e[4]] = true;
        line.c = !e[5] ? 'var(--gsp-fg)' : e[3] === f ? '#f97316' : '#8b5cf6';  // directed: out orange, in violet
        line.w *= 1.5;
        line.o = 1;
      } else if (f != null) {
        line.o = 0.12;
      }
      addEdge(e, line);
    });
    function fade(i) { return f == null || near[i] ? 1 : 0.15; }
    function haze(s) { return Math.max(0.7, Math.min(1, 1 - (1 - s) * 2)); }
    var stemAt = new Set(d.stems.map(function (t) { return String(t.p); }));
    var nearAt = new Set(Object.keys(near).map(function (i) { return String(d.nodes[i].p); }));
    d.nodes.forEach(function (n, id) {
      if (!shown(n.l)) return;
      var q = map(n.p), fill = n.c;
      items.push({ z: q[2], s: [{ k: 'dot', p: q, r: n.r * q[3], c: fill, edge: true, tip: n.tip, id: id, o: fade(id) * haze(q[3] / cam.zoom) * (n.op >= 0 ? n.op : shown(-(n.l + 1)) && stemAt.has(String(n.p)) ? 0.65 : 1), cut: d.planar && shade > 0 && Math.abs(n.p[2]) < 0.5 * n.r / cam.k ? Math.sin(cam.el * Math.PI / 180) : null }].concat(n.s && n.r * q[3] >= 7 ? [{ k: 'text', p: q, s: n.s, f: fill, size: Math.min(n.r * 0.9, 14 * Math.max(1, n.r / 16)) * q[3], o: fade(id) * haze(q[3] / cam.zoom) }] : []) });
    });
    d.stems.forEach(function (t) {
      if (!shown(-(t.l + 1))) return;
      var a = map(t.p), h = upright(t), b = h == null ? map(t.q) : [a[0], a[1] - h * cam.k * a[3], a[2], a[3]], dx = b[0] - a[0], dy = b[1] - a[1], len = Math.hypot(dx, dy);
      // The stem starts at the centre of the node, on the plane, so it stays put when the graph is hidden. The ball is
      // drawn over it; the value label is kept outside the ball. A zero value is a dot at the centre.
      var ux = len > 1e-9 ? dx / len : 0, uy = len > 1e-9 ? dy / len : -1;
      var s = [{ k: 'line', a: a, b: b, c: t.c, w: 3 * (a[3] + b[3]) / 2 }, { k: 'dot', p: b, r: 4 * b[3], c: t.c }];
      var reach = Math.max(len, t.r * a[3]) + 14 * b[3];
      var label = t.s ? [{ k: 'text', p: [a[0] + ux * reach, a[1] + uy * reach], s: t.s, c: t.c, size: 12 * b[3] }] : [];
      var faded = f != null && !nearAt.has(String(t.p));
      s.concat(label).forEach(function (x) { x.o = (faded ? 0.15 : 1) * haze(a[3] / cam.zoom); });
      items.push({ z: a[2] - 1e-6, s: s });
      items.push({ z: a[2] + 1e-6, s: label });
    });
    items.sort(function (a, b) { return a.z - b.z; }).forEach(function (i) { out.push.apply(out, i.s); });
    var n0 = d.nodes[0];
    if (d.bar.length && (!d.stems.length || (n0 && n0.c === n0.t))) {
      var x = W - 56, y = 130, h = 240, step = h / d.bar.length, max = Math.round(d.barMax * 1000) / 1000, min = Math.round(d.barMin * 1000) / 1000;
      d.bar.forEach(function (c, i) {
        var yy = y + h - (i + 1) * step;
        out.push({ k: 'poly', p: [[x, yy], [x + 12, yy], [x + 12, yy + step + 0.5], [x, yy + step + 0.5]], c: c, a: 1 });
      });
      out.push({ k: 'text', p: [x + 6, y - 12], s: (d.barMin === -d.barMax ? '+' : '') + max, c: 'var(--gsp-fg)', size: 11 });
      out.push({ k: 'text', p: [x + 6, y + h + 12], s: '' + min, c: 'var(--gsp-fg)', size: 11 });
    }
    return out;
  }

  var balls = 0;
  function toSvg(list, el) {
    var ids = {}, defs = '';
    function ball(c) {
      if (!ids[c]) {
        ids[c] = 'gsp-ball-' + (++balls);
        var v = rgba(c, el);
        function tone(m, a) { return 'rgb(' + [0, 1, 2].map(function (i) { return Math.round(255 * Math.min(1, v[i] * m + a)); }).join(',') + ')'; }
        var g = style.ball;
        defs += '<radialGradient id="' + ids[c] + '" cx="' + g.cx + '" cy="' + g.cy + '" r="' + g.r + '">' + g.stops.map(function (t) { return '<stop offset="' + t[0] + '" stop-color="' + tone(t[1], t[2]) + '"/>'; }).join('') + '</radialGradient>';
      }
      return 'url(#' + ids[c] + ')';
    }
    var body = list.map(function (s) {
      var op = s.o != null && s.o < 1 ? ' opacity="' + s.o + '"' : '';
      if (s.k === 'line') return '<line' + op + ' x1="' + s.a[0] + '" y1="' + s.a[1] + '" x2="' + s.b[0] + '" y2="' + s.b[1] + '" stroke-linecap="round" stroke-width="' + s.w + '" style="stroke:' + esc(s.c) + '"/>';
      if (s.k === 'poly') return '<polygon points="' + s.p.map(function (p) { return p[0] + ',' + p[1]; }).join(' ') + '" style="fill:' + esc(s.c) + ';fill-opacity:' + s.a + '"/>';
      if (s.k === 'dot') return '<circle' + op + ' cx="' + s.p[0] + '" cy="' + s.p[1] + '" r="' + s.r + '"' + ' style="fill:' + ball(s.c) + '">' + (s.tip ? '<title>' + esc(s.tip) + '</title>' : '') + '</circle>' + (s.cut != null && s.cut < 0.999 ? '<path' + op + ' d="M' + (s.p[0] - s.r) + ' ' + s.p[1] + 'A' + s.r + ' ' + s.r * s.cut + ' 0 0 0 ' + (s.p[0] + s.r) + ' ' + s.p[1] + 'A' + s.r + ' ' + s.r + ' 0 0 1 ' + (s.p[0] - s.r) + ' ' + s.p[1] + 'Z" style="fill:var(--gsp-bg);fill-opacity:' + style.veil + ';pointer-events:none"/>' : '');
      return '<text' + op + ' x="' + s.p[0] + '" y="' + s.p[1] + '" dy="0.35em" text-anchor="middle" style="fill:' + (s.f ? ink(s.f, el) : esc(s.c)) + ';font-size:' + s.size + 'px;pointer-events:none">' + esc(s.s) + '</text>';
    }).join('');
    return '<defs>' + defs + '</defs>' + body;
  }

  // Large graphs: positions live in static GPU buffers and the camera is a set of uniforms, so rotating and zooming
  // cost one draw call. Edges are one-pixel lines and nodes are point sprites; no arrows, labels, loops or plane.
  var BIG = 2000;  // edges
  function bigView(canvas, d, cam, root) {
    var gl = canvas.getContext('webgl', { antialias: true, preserveDrawingBuffer: true });
    if (!gl) return null;
    // the same projection as rotate() and persp()
    var vs = 'attribute vec3 p;attribute vec4 c;attribute float r;uniform vec2 a,e;uniform float D,z,k,w,px;varying vec4 col;'
      + 'void main(){float x=a.x*p.x-a.y*p.y,y=a.y*p.x+a.x*p.y;vec3 q=vec3(x,y*e.y+p.z*e.x,p.z*e.y-y*e.x);float s=z*D/max(D-q.z,.25*D);'
      + 'gl_Position=vec4((w+q.x*s*k)/400.-1.,q.y*s*k/250.,-q.z/(2.*D),1);gl_PointSize=2.*r*s*px;col=c;}';
    var fs = 'precision mediump float;uniform float dots,dim;varying vec4 col;void main(){float a=col.a*dim;vec3 rgb=col.rgb;'
      + 'if(dots>.5){vec2 v=gl_PointCoord*2.-1.;float q=dot(v,v);if(q>1.)discard;rgb*=.65+.35*sqrt(1.-q);}gl_FragColor=vec4(rgb*a,a);}';
    var prog = gl.createProgram();
    [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]].forEach(function (x) {
      var sh = gl.createShader(x[0]); gl.shaderSource(sh, x[1]); gl.compileShader(sh); gl.attachShader(prog, sh);
    });
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) return null;
    gl.useProgram(prog);
    var at = ['p', 'c', 'r'].map(function (n) { var i = gl.getAttribLocation(prog, n); gl.enableVertexAttribArray(i); return i; });
    var un = {};
    ['a', 'e', 'D', 'z', 'k', 'w', 'px', 'dots', 'dim'].forEach(function (n) { un[n] = gl.getUniformLocation(prog, n); });
    var edges = { b: gl.createBuffer(), n: 0 }, nodes = { b: gl.createBuffer(), n: 0 }, strong = { b: gl.createBuffer(), n: 0 };
    var focus = null, theme = null;

    function upload(buf, v, usage) { gl.bindBuffer(gl.ARRAY_BUFFER, buf.b); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(v), usage); buf.n = v.length / 8; }
    function push(v, p, c, a, r) { v.push(p[0], p[1], p[2], c[0], c[1], c[2], c[3] * a, r); }
    function shown(l) { return !(d.hidden && d.hidden[l]); }
    function build() {
      var v = [], col = rgba('var(--gsp-edge)', root), thin = Math.max(0.05, Math.min(1, Math.sqrt(200 / d.edges.length)));
      d.edges.forEach(function (e) { if (shown(e[2])) { push(v, e[0], col, thin, 0); push(v, e[1], col, thin, 0); } });
      upload(edges, v, gl.STATIC_DRAW);
      v = [];
      d.nodes.forEach(function (n) { if (shown(n.l)) push(v, n.p, rgba(n.c, root), n.op >= 0 ? n.op : 1, n.r); });
      upload(nodes, v, gl.STATIC_DRAW);
    }
    function highlight(f) {  // the edges of the focused node
      var v = [];
      if (f != null) d.edges.forEach(function (e) {
        if (!shown(e[2]) || (e[3] !== f && e[4] !== f)) return;
        var c = rgba(!e[5] ? 'var(--gsp-fg)' : e[3] === f ? '#f97316' : '#8b5cf6', root);
        push(v, e[0], c, 1, 0); push(v, e[1], c, 1, 0);
      });
      upload(strong, v, gl.DYNAMIC_DRAW);
    }
    function draw(buf, mode, dots, dim) {
      if (!buf.n) return;
      gl.bindBuffer(gl.ARRAY_BUFFER, buf.b);
      [[3, 0], [4, 12], [1, 28]].forEach(function (x, i) { gl.vertexAttribPointer(at[i], x[0], gl.FLOAT, false, 32, x[1]); });
      gl.uniform1f(un.dots, dots); gl.uniform1f(un.dim, dim); gl.drawArrays(mode, 0, buf.n);
    }
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); gl.depthFunc(gl.LEQUAL);
    var view = {
      dirty: true,  // set when positions or visibility change
      render: function () {
        var f = d.pinned != null ? d.pinned : d.hover, t = cssVar(root, '--gsp-edge') + cssVar(root, '--gsp-fg');
        if (t !== theme) { theme = t; view.dirty = true; }
        if (view.dirty) build();
        if (view.dirty || f !== focus) highlight(focus = f);
        view.dirty = false;
        var az = cam.az * Math.PI / 180, el = cam.el * Math.PI / 180;
        gl.viewport(0, 0, canvas.width, canvas.height); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
        gl.uniform2f(un.a, Math.cos(az), Math.sin(az)); gl.uniform2f(un.e, Math.cos(el), Math.sin(el));
        gl.uniform1f(un.D, cam.dist / Math.min(cam.zoom, MAX_DOLLY)); gl.uniform1f(un.z, cam.zoom);
        gl.uniform1f(un.k, cam.k); gl.uniform1f(un.w, cam.w); gl.uniform1f(un.px, canvas.width / W);
        gl.disable(gl.DEPTH_TEST);  // translucent lines need no order
        draw(edges, gl.LINES, 0, f != null ? 0.3 : 1); draw(strong, gl.LINES, 0, 1);
        gl.enable(gl.DEPTH_TEST);
        draw(nodes, gl.POINTS, 1, 1);
      },
      pick: function (p) {  // the nearest node under the pointer, else null
        var best = null, depth = -Infinity;
        d.nodes.forEach(function (n, id) {
          if (!shown(n.l)) return;
          var q = rotate(n.p, cam.az, cam.el), s = persp(q, cam);
          if (q[2] > depth && Math.hypot(cam.w + q[0] * s * cam.k - p[0], H / 2 - q[1] * s * cam.k - p[1]) <= n.r * s + 4) { best = id; depth = q[2]; }
        });
        return best;
      }
    };
    return view;
  }

  function glView(canvas) {
    var gl = canvas.getContext('webgl', { antialias: true, preserveDrawingBuffer: true });
    var sharp = gl && gl.getExtension('OES_standard_derivatives');
    if (!gl) return null;
    function shader(type, src) { var s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return s; }
    var prog = gl.createProgram();
    gl.attachShader(prog, shader(gl.VERTEX_SHADER, 'attribute vec2 p,u;attribute vec4 c;attribute float m;varying vec2 v;varying vec4 k;varying float t;void main(){v=u;k=c;t=m;gl_Position=vec4(p.x/400.-1.,1.-p.y/250.,0,1);}'));
    gl.attachShader(prog, shader(gl.FRAGMENT_SHADER, (sharp ? '#extension GL_OES_standard_derivatives : enable\n' : '') + 'precision mediump float;varying vec2 v;varying vec4 k;varying float t;void main(){float r=length(v);float a=k.a*(1.-smoothstep(' + (sharp ? '1.-1.5*fwidth(r)' : '.9') + ',1.,r));vec3 col=k.rgb;'
      + 'if(t>.5){vec3 n=vec3(v,sqrt(max(0.,1.-r*r))),l=normalize(vec3(-.5,-.6,.65)),h=normalize(l+vec3(0,0,1));col=k.rgb*(.4+.75*max(dot(n,l),0.))+.45*pow(max(dot(n,h),0.),32.);}'
      + 'if(t>2.5&&v.y>(t-3.)*sqrt(max(0.,1.-v.x*v.x)))a*=.4;gl_FragColor=vec4(col*a,a);}'));
    gl.linkProgram(prog); gl.useProgram(prog);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    [['p', 2, 0], ['u', 2, 8], ['c', 4, 16], ['m', 1, 32]].forEach(function (a) {
      var i = gl.getAttribLocation(prog, a[0]);
      gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, a[1], gl.FLOAT, false, 36, a[2]);
    });
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    return function (list, el) {
      var v = [];
      function push(x, y, ux, uy, c, m) { v.push(x, y, ux, uy, c[0], c[1], c[2], c[3], m || 0); }
      function quad(p, u, c, m) { [0, 1, 2, 0, 2, 3].forEach(function (i) { push(p[i][0], p[i][1], u[i][0], u[i][1], c, m); }); }
      var flat = [[0, 0], [0, 0], [0, 0], [0, 0]], disc = [[-1, -1], [1, -1], [1, 1], [-1, 1]];
      function dim(c, o) { return o == null ? c : [c[0], c[1], c[2], c[3] * o]; }
      function dot(p, r, c, m) { quad(disc.map(function (d) { return [p[0] + d[0] * r, p[1] + d[1] * r]; }), disc, c, m); }
      list.forEach(function (s) {
        if (s.k === 'poly') { var c = rgba(s.c, el); quad(s.p, flat, [c[0], c[1], c[2], s.a]); }
        else if (s.k === 'line') {
          var dx = s.b[0] - s.a[0], dy = s.b[1] - s.a[1], l = Math.hypot(dx, dy) || 1, nx = -dy / l * s.w / 2, ny = dx / l * s.w / 2;
          quad([[s.a[0] + nx, s.a[1] + ny], [s.b[0] + nx, s.b[1] + ny], [s.b[0] - nx, s.b[1] - ny], [s.a[0] - nx, s.a[1] - ny]], flat, dim(rgba(s.c, el), s.o));
        } else if (s.k === 'dot') {
          dot(s.p, s.r, dim(rgba(s.c, el), s.o), s.cut != null ? 3 + s.cut : 1);
        }
      });
      gl.viewport(0, 0, canvas.width, canvas.height); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(v), gl.DYNAMIC_DRAW);
      gl.drawArrays(gl.TRIANGLES, 0, v.length / 9);
    };
  }

  function download(name, url) { var a = document.createElement('a'); a.download = name; a.href = url; a.click(); }

  var BTN = 'border:1px solid var(--gsp-btn-line);background:var(--gsp-btn-bg);color:var(--gsp-fg);border-radius:6px;padding:3px 9px;cursor:pointer';
  var ICON_BTN = 'display:inline-flex;align-items:center;justify-content:center;width:28px;height:28px;padding:0;border:1px solid transparent;background:transparent;color:var(--gsp-fg);border-radius:6px;cursor:pointer';
  // 16x16 line icons drawn with currentColor, so they follow the theme
  var ICONS = {
    top: '<rect x="3" y="3" width="10" height="10" rx="1"/><circle cx="8" cy="8" r="1.6"/>',
    tilt: '<path d="M8 2l5 3v6l-5 3-5-3V5z"/><path d="M8 8l5-3M8 8L3 5M8 8v6"/>',
    zoomin: '<circle cx="7" cy="7" r="4.5"/><path d="M10.5 10.5L14 14M5 7h4M7 5v4"/>',
    zoomout: '<circle cx="7" cy="7" r="4.5"/><path d="M10.5 10.5L14 14M5 7h4"/>',
    reset: '<path d="M2.5 8L8 3l5.5 5M4 7v6h8V7"/>',
    save: '<path d="M8 2v8M4.5 7L8 10.5 11.5 7M3 13h10"/>'
  };
  function button(parent, label, fn, icon) {
    var b = document.createElement('button');
    b.type = 'button'; b.onclick = fn;
    if (icon && ICONS[icon]) {
      b.style.cssText = ICON_BTN;
      b.innerHTML = '<svg viewBox="0 0 16 16" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' + ICONS[icon] + '</svg>';
      b.setAttribute('aria-label', label);
      b.onmouseenter = function () { b.style.background = 'var(--gsp-btn-bg)'; b.style.borderColor = 'var(--gsp-btn-line)'; };
      b.onmouseleave = function () { b.style.background = 'transparent'; b.style.borderColor = 'transparent'; };
    } else {
      b.textContent = label; b.style.cssText = BTN;
    }
    parent.appendChild(b); return b;
  }


  // ---- 2D plots: the SVG is drawn by the library; zoom and pan re-map it and redraw grid and ticks.

  // ---- legend: one entry per plot; a click shows or hides that plot (onChange gets {layerIndex: hidden}).
  // `hint` is the corner used for position 'auto'; `inset()` (optional) gives the free area inside the stage.
  function legend(host, stage, ui, onChange, hint, inset) {
    var entries = ui.entries || [];
    if (ui.legend === false || !entries.length) return null;
    var pos = ui.legendPos && ui.legendPos !== 'auto' ? ui.legendPos : (hint || 'top-right');
    var outside = pos === 'outside', hidden = {};
    var box = document.createElement('div');
    box.className = 'gsp-legend';
    box.style.cssText = 'display:flex;gap:2px;font:12px system-ui,sans-serif;color:var(--gsp-fg);' + (outside
      ? 'flex-direction:row;flex-wrap:wrap;justify-content:center;padding:2px 6px'
      : 'position:absolute;z-index:2;flex-direction:column;padding:4px 6px;border:1px solid var(--gsp-btn-line);border-radius:6px;background:var(--gsp-bg);opacity:.92');
    var items = {};  // entry number -> a function that redraws its button
    entries.forEach(function (e) {
      var b = document.createElement('button');
      b.type = 'button';
      b.title = 'Click to show or hide';
      b.style.cssText = 'display:flex;align-items:center;gap:6px;border:0;background:transparent;color:inherit;cursor:pointer;padding:2px 4px;font:inherit;text-align:left';
      var sw = document.createElement('span');
      sw.style.cssText = 'width:14px;height:4px;border-radius:2px;flex:none;background:' + e.color;
      var t = document.createElement('span');
      t.textContent = e.label;
      b.appendChild(sw); b.appendChild(t);
      items[e.i] = function () {
        b.style.opacity = hidden[e.i] ? '0.4' : '1';
        t.style.textDecoration = hidden[e.i] ? 'line-through' : 'none';
      };
      b.onclick = function () {
        hidden[e.i] = !hidden[e.i];
        // a graph takes its signal (entry -(i + 1)) with it; the signal entry only changes itself
        var signal = -(e.i + 1);
        if (e.i >= 0 && items[signal]) { hidden[signal] = hidden[e.i]; items[signal](); }
        items[e.i]();
        onChange(hidden);
      };
      box.appendChild(b);
    });
    function place() {
      if (outside) return;
      var a = inset ? inset() : { left: 8, top: 8, right: 8, bottom: 8 };
      box.style.top = box.style.bottom = box.style.left = box.style.right = 'auto';
      box.style[pos.indexOf('top') === 0 ? 'top' : 'bottom'] = a[pos.indexOf('top') === 0 ? 'top' : 'bottom'] + 'px';
      box.style[pos.indexOf('left') > 0 ? 'left' : 'right'] = a[pos.indexOf('left') > 0 ? 'left' : 'right'] + 'px';
    }
    if (outside) host.insertBefore(box, stage); else stage.appendChild(box);
    place();
    onWindow(box, 'resize', place);
    return box;
  }

  function niceTicks(lo, hi) {
    var out = [];
    if (!isFinite(lo) || !isFinite(hi) || !(hi > lo)) return out;
    var raw = (hi - lo) / 6, mag = Math.pow(10, Math.floor(Math.log10(raw))), f = raw / mag;
    var step = (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * mag, eps = step * 1e-9;
    var first = Math.ceil((lo - eps) / step);
    for (var i = 0; i <= 200; i++) {
      var v = (first + i) * step;
      if (v > hi + eps) break;
      out.push(Math.abs(v) < eps ? 0 : v);
    }
    return out;
  }

  function logTicks(lo, hi) {
    var out = [];
    if (!(lo > 0) || !(hi > lo) || !isFinite(hi)) return out;
    var k0 = Math.ceil(Math.log10(lo) - 1e-9), k1 = Math.floor(Math.log10(hi) + 1e-9), fine = (k1 - k0) < 2;
    for (var k = k0 - (fine ? 1 : 0); k <= k1; k++) {
      [1, 2, 5].forEach(function (m) {
        if (m !== 1 && !fine) return;
        var v = m * Math.pow(10, k);
        if (v >= lo * (1 - 1e-9) && v <= hi * (1 + 1e-9)) out.push(v);
      });
    }
    return out;
  }

  function tickText(v) {
    if (!isFinite(v)) return '';
    return Math.abs(v) < 1e-12 ? '0' : String(parseFloat(v.toPrecision(6)));
  }

  function svgEl(name, attrs, text) {
    var e = document.createElementNS(NS, name);
    Object.keys(attrs).forEach(function (k) { e.setAttribute(k, attrs[k]); });
    if (text != null) e.textContent = text;
    return e;
  }

  function mount2d(root, d) {
    var stage = root.querySelector('.gsp-stage'), svg = stage.querySelector('svg');
    var meta = svg && JSON.parse(svg.getAttribute('data-gsp-plot2d') || 'null');
    if (!meta) return;
    var ML = meta.ml, MT = meta.mt, PW = meta.pw, PH = meta.ph, ui = d.ui || {};

    // limits are tracked in axis units: log10 of the value on a log axis
    function lims(a) { return a.log ? [Math.log10(a.lo), Math.log10(a.hi)] : [a.lo, a.hi]; }
    var home = { x: lims(meta.x), y: lims(meta.y) };
    var cur = { x: home.x.slice(), y: home.y.slice() };
    function span(l) { return l[1] - l[0]; }

    var segs = [].slice.call(svg.querySelectorAll('.gsp-seg'));
    segs.forEach(function (p) { p.style.vectorEffect = 'non-scaling-stroke'; });
    var dots = [].slice.call(svg.querySelectorAll('circle.gsp-pt')).map(function (c) { return { el: c, x: +c.getAttribute('cx'), y: +c.getAttribute('cy') }; });
    var texts = [].slice.call(svg.querySelectorAll('.gsp-layer text')).map(function (t) { return { el: t, x: +t.getAttribute('x'), y: +t.getAttribute('y') }; });
    var axesG = svg.querySelector('.gsp-axes'), grid = svg.querySelector('.gsp-grid');
    stage.style.position = 'relative';

    function ticks(a, l) {
      var lo = a.log ? Math.pow(10, l[0]) : l[0], hi = a.log ? Math.pow(10, l[1]) : l[1];
      if (a.ticks && a.ticks.length) return a.ticks.filter(function (t) { return isFinite(t) && t >= lo && t <= hi; });
      return a.log ? logTicks(lo, hi) : niceTicks(lo, hi);
    }
    function unit(a, l, v) { return ((a.log ? Math.log10(v) : v) - l[0]) / span(l); }

    function drawAxes() {
      var xt = ticks(meta.x, cur.x), yt = ticks(meta.y, cur.y), gd = '';
      if (axesG) while (axesG.firstChild) axesG.removeChild(axesG.firstChild);
      xt.forEach(function (t) {
        var p = ML + unit(meta.x, cur.x, t) * PW;
        if (!isFinite(p)) return;
        gd += 'M' + p + ' ' + MT + 'V' + (MT + PH);
        if (meta.frame && axesG) {
          axesG.appendChild(svgEl('line', { 'class': 'gsp-tick', x1: p, y1: MT + PH, x2: p, y2: MT + PH + 4 }));
          axesG.appendChild(svgEl('text', { x: p, y: MT + PH + 18, 'text-anchor': 'middle' }, tickText(t)));
        }
      });
      yt.forEach(function (t) {
        var p = MT + PH - unit(meta.y, cur.y, t) * PH;
        if (!isFinite(p)) return;
        gd += 'M' + ML + ' ' + p + 'H' + (ML + PW);
        if (meta.frame && axesG) {
          axesG.appendChild(svgEl('line', { 'class': 'gsp-tick', x1: ML - 4, y1: p, x2: ML, y2: p }));
          axesG.appendChild(svgEl('text', { x: ML - 8, y: p, dy: '0.32em', 'text-anchor': 'end' }, tickText(t)));
        }
      });
      if (meta.grid) {
        if (!grid) { grid = svgEl('path', { 'class': 'gsp-grid' }); svg.insertBefore(grid, svg.querySelector('clipPath')); }
        grid.setAttribute('d', gd);
      }
    }

    // x' = a*x + b for every drawn coordinate, derived from how the limits moved since the first draw
    function apply() {
      var ax = span(home.x) / span(cur.x), bx = ML * (1 - ax) + (home.x[0] - cur.x[0]) / span(cur.x) * PW;
      var ay = span(home.y) / span(cur.y), by = (MT + PH) * (1 - ay) - PH * (home.y[0] - cur.y[0]) / span(cur.y);
      var tr = 'matrix(' + ax + ' 0 0 ' + ay + ' ' + bx + ' ' + by + ')';
      segs.forEach(function (p) { p.setAttribute('transform', tr); });
      dots.forEach(function (o) { o.el.setAttribute('cx', ax * o.x + bx); o.el.setAttribute('cy', ay * o.y + by); });
      texts.forEach(function (o) { o.el.setAttribute('x', ax * o.x + bx); o.el.setAttribute('y', ay * o.y + by); });
      drawAxes();
    }

    function clamp(v) { return Math.max(0, Math.min(1, v)); }
    function at(ev) {
      var pt = svg.createSVGPoint(); pt.x = ev.clientX; pt.y = ev.clientY;
      var q = pt.matrixTransform(svg.getScreenCTM().inverse());
      return { x: q.x, y: q.y, ux: clamp((q.x - ML) / PW), uy: clamp(1 - (q.y - MT) / PH) };
    }
    function zoomAt(ux, uy, f) {
      [['x', ux], ['y', uy]].forEach(function (a) {
        var l = cur[a[0]], s = span(l), c = l[0] + a[1] * s, ns = s / f;
        cur[a[0]] = [c - a[1] * ns, c + (1 - a[1]) * ns];
      });
      apply();
    }
    function reset() { cur = { x: home.x.slice(), y: home.y.slice() }; apply(); }
    function saveFile() {
      var copy = svg.cloneNode(true);
      copy.setAttribute('xmlns', NS);
      copy.removeAttribute('data-gsp-plot2d');
      download('graph.svg', 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(new XMLSerializer().serializeToString(copy)));
    }

    svg.style.touchAction = 'none';
    svg.style.userSelect = 'none';
    svg.style.cursor = 'grab';
    svg.addEventListener('wheel', function (e) {
      e.preventDefault();
      var q = at(e);
      zoomAt(q.ux, q.uy, e.deltaY < 0 ? 1.15 : 1 / 1.15);
    }, { passive: false });
    var drag = null;
    svg.addEventListener('pointerdown', function (e) {
      var q = at(e);
      drag = { x: q.x, y: q.y, lx: cur.x.slice(), ly: cur.y.slice() };
      svg.setPointerCapture(e.pointerId); svg.style.cursor = 'grabbing';
    });
    svg.addEventListener('pointermove', function (e) {
      if (!drag) return;
      var q = at(e), dx = (q.x - drag.x) / PW, dy = (q.y - drag.y) / PH;
      cur.x = [drag.lx[0] - dx * span(drag.lx), drag.lx[1] - dx * span(drag.lx)];
      cur.y = [drag.ly[0] + dy * span(drag.ly), drag.ly[1] + dy * span(drag.ly)];
      apply();
    });
    function end() { drag = null; svg.style.cursor = 'grab'; }
    svg.addEventListener('pointerup', end);
    svg.addEventListener('pointercancel', end);
    svg.addEventListener('dblclick', reset);

    // legend: placed in the corner of the plot area that holds the least data
    function emptiestCorner() {
      var pts = dots.map(function (o) { return [o.x, o.y]; });
      segs.slice(0, 300).forEach(function (p) {
        var n = p.getTotalLength ? p.getTotalLength() : 0;
        for (var i = 0; n && i <= 12; i++) { var q = p.getPointAtLength(n * i / 12); pts.push([q.x, q.y]); }
      });
      var cw = PW * 0.3, ch = PH * 0.25, best = null;
      [['top-right', ML + PW - cw, MT], ['top-left', ML, MT], ['bottom-right', ML + PW - cw, MT + PH - ch], ['bottom-left', ML, MT + PH - ch]].forEach(function (c) {
        var n = pts.filter(function (q) { return q[0] >= c[1] && q[0] <= c[1] + cw && q[1] >= c[2] && q[1] <= c[2] + ch; }).length;
        if (!best || n < best.n) best = { n: n, pos: c[0] };
      });
      return best.pos;
    }
    function plotInset() {  // the plot area in stage pixels (the viewBox is 800 x 500, centred)
      var r = svg.getBoundingClientRect(), st = stage.getBoundingClientRect();
      var k = Math.min(r.width / 800, r.height / 500), ox = r.left - st.left + (r.width - 800 * k) / 2, oy = r.top - st.top + (r.height - 500 * k) / 2;
      return { left: ox + (ML + 6) * k, top: oy + (MT + 6) * k, right: st.width - (ox + (ML + PW - 6) * k), bottom: st.height - (oy + (MT + PH - 6) * k) };
    }
    var layers = [].slice.call(svg.querySelectorAll('.gsp-layer'));
    legend(root, stage, ui, function (hidden) {
      layers.forEach(function (g) { g.style.display = hidden[+g.getAttribute('data-i')] ? 'none' : ''; });
    }, emptiestCorner(), plotInset);

    if (ui.toolbar !== 'off') {
      var bar = document.createElement('div');
      bar.style.cssText = 'display:flex;gap:2px;flex-wrap:wrap;justify-content:flex-end;font:12px system-ui,sans-serif;padding:4px';
      [
        { icon: 'zoomin', title: 'Zoom in', run: function () { zoomAt(0.5, 0.5, 1.25); } },
        { icon: 'zoomout', title: 'Zoom out', run: function () { zoomAt(0.5, 0.5, 0.8); } },
        { icon: 'reset', title: 'Reset view', run: reset },
        { icon: 'save', title: 'Save SVG', run: saveFile }
      ].forEach(function (t) { button(bar, t.title, t.run, t.icon).title = t.title; });
      root.insertBefore(bar, stage);
    }
  }

  function mount(root) {
    if (!root || root.gspMounted) return;
    root.gspMounted = true;
    var d = JSON.parse(root.querySelector('script[type="application/json"]').textContent);
    if (d.kind === 'plot2d') { mount2d(root, d); return; }
    var mode = root.getAttribute('data-mode'), stage = root.querySelector('.gsp-stage');
    var cam = { az: d.az, el: d.el };
    root.gspCam = cam;  // a live update carries it over to the new element
    var home = JSON.stringify([d.nodes, d.edges, d.stems]);
    function restore() { if (fast) fast.dirty = true; var h = JSON.parse(home); d.nodes = h[0]; d.edges = h[1]; d.stems = h[2]; d.pinned = d.hover = null; }
    stage.style.userSelect = 'none';  // dragging rotates; it must not select the labels
    fit(d, cam);
    if (root.gspKeep) { cam.az = root.gspKeep.az; cam.el = root.gspKeep.el; fit(d, cam); cam.zoom = root.gspKeep.zoom; }

    var svg = stage.querySelector('svg');
    if (!svg) {
      svg = document.createElementNS(NS, 'svg');
      svg.setAttribute('viewBox', '0 0 800 500');
      svg.setAttribute('style', 'width:100%;height:100%;display:none;font-family:system-ui,sans-serif');
      stage.appendChild(svg);
    }
    var layer = svg.querySelector('g.gsp-scene-g') || svg.appendChild(document.createElementNS(NS, 'g'));
    layer.setAttribute('class', 'gsp-scene-g');

    var box = null, gl = null, over = null, draw2d = null, current = 'svg', list = [], fast = null;
    var large = d.edges.length > BIG && !d.stems.length;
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
      if (large) fast = bigView(cs[0], d, cam, root); else gl = glView(cs[0]);
      over = cs[1];
      if (!gl && !fast) { box = null; return false; }
      draw2d = over.getContext('2d'); draw2d.setTransform(ratio, 0, 0, ratio, 0, 0);
      stage.appendChild(box); return true;
    }

    function render() {
      if (fast && current === 'webgl') { fast.render(); return; }
      list = shapes(d, cam);
      if (current === 'svg') { layer.innerHTML = toSvg(list, svg); return; }
      gl(list, root);
      draw2d.clearRect(0, 0, W, H); draw2d.textAlign = 'center'; draw2d.textBaseline = 'middle';
      list.forEach(function (s) {
        if (s.k !== 'text') return;
        var c = s.f ? ink(s.f, root) : s.c;
        if (c.indexOf('var(') === 0) c = cssVar(root, c.slice(4, -1));
        draw2d.font = s.size + 'px system-ui, sans-serif'; draw2d.fillStyle = c; draw2d.globalAlpha = s.o != null ? s.o : 1; draw2d.fillText(s.s, s.p[0], s.p[1]);
      });
    }

    function use(name) {
      if (name === 'webgl' && !box && !makeGl()) { name = 'svg'; note.textContent = 'WebGL is not available'; }
      current = name;
      svg.style.display = name === 'svg' ? 'block' : 'none';
      if (box) box.style.display = name === 'webgl' ? 'block' : 'none';
      if (save) { save.title = name === 'svg' ? 'Save SVG' : 'Save PNG'; save.setAttribute('aria-label', save.title); }
      render();
    }

    var ui = d.ui || {};
    function view(az, el) { cam.az = az; cam.el = el; fit(d, cam); render(); }
    function zoom(f) { cam.zoom = Math.max(0.25, Math.min(8, cam.zoom * f)); render(); }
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
      { cap: 'camera', icon: 'top', title: 'Top view', run: function () { view(0, 90); } },
      { cap: 'camera', icon: 'tilt', title: 'Tilted view', run: function () { view(-20, 35); } },
      { cap: 'zoom', icon: 'zoomin', title: 'Zoom in', run: function () { zoom(1.25); } },
      { cap: 'zoom', icon: 'zoomout', title: 'Zoom out', run: function () { zoom(0.8); } },
      { cap: 'camera', icon: 'reset', title: 'Reset camera, zoom and node positions', run: function () { restore(); view(d.az, d.el); } },
      { cap: 'save', icon: 'save', title: 'Save SVG', id: 'save', run: saveFile }
    ];
    var save = null;
    if (ui.toolbar !== 'off') {
      var bar = document.createElement('div');
      bar.style.cssText = 'display:flex;gap:2px;flex-wrap:wrap;justify-content:flex-end;font:12px system-ui,sans-serif;padding:4px';
      tools.forEach(function (t) {
        if (!caps[t.cap]) return;
        var b = button(bar, t.title, t.run, t.icon);
        b.title = t.title;
        if (t.id === 'save') save = b;
      });
      root.insertBefore(bar, stage);
    }

    // Messages sit on the stage, outside the toolbar.
    stage.style.position = 'relative';
    var note = document.createElement('span');
    note.style.cssText = 'position:absolute;left:8px;bottom:6px;z-index:2;font:12px system-ui,sans-serif;opacity:.7';
    stage.appendChild(note);
    legend(root, stage, ui, function (hidden) { d.hidden = hidden; if (fast) fast.dirty = true; render(); }, 'top-right');

    function local(e) {  // pointer position in the 800 x 500 drawing
      var r = (current === 'svg' ? svg : box).getBoundingClientRect(), k = Math.min(r.width / W, r.height / H);
      return [(e.clientX - r.left - (r.width - W * k) / 2) / k, (e.clientY - r.top - (r.height - H * k) / 2) / k];
    }
    function pick(p) {  // the topmost node under the pointer, else null
      if (fast && current === 'webgl') return fast.pick(p);
      for (var i = list.length - 1; i >= 0; i--) {
        var s = list[i];
        if (s.id != null && Math.hypot(s.p[0] - p[0], s.p[1] - p[1]) <= s.r + 4) return s.id;
      }
      return null;
    }
    // Moves a node with its edges and stems by (dx, dy) drawing units. A tilted planar graph stays in its plane.
    function moveNode(id, dx, dy) {
      var a = cam.az * Math.PI / 180, t = cam.el * Math.PI / 180, D = cam.dist / Math.min(cam.zoom, MAX_DOLLY);
      var q = rotate(d.nodes[id].p, cam.az, cam.el), f = persp(q, cam);
      var sx = (q[0] * f + dx / cam.k) / cam.zoom, sy = (q[1] * f - dy / cam.k) / cam.zoom;  // where the node has to appear
      var m;
      if (d.planar && cam.el > 10) {  // intersect the view ray with the graph plane
        var den = D * Math.sin(t) - sy * Math.cos(t);
        if (den <= 1e-9) return;
        var Y = sy * D / den, X = sx * (D + Y * Math.cos(t)) / D, p = d.nodes[id].p;
        m = [Math.cos(a) * X + Math.sin(a) * Y - p[0], Math.cos(a) * Y - Math.sin(a) * X - p[1], 0];
      } else {  // keep the depth of the node
        var u = sx * cam.zoom / f - q[0], v = sy * cam.zoom / f - q[1], y = v * Math.sin(t);
        m = [Math.cos(a) * u + Math.sin(a) * y, Math.cos(a) * y - Math.sin(a) * u, v * Math.cos(t)];
      }
      function shift(p) { p[0] += m[0]; p[1] += m[1]; p[2] += m[2]; }
      var at = String(d.nodes[id].p);
      d.stems.forEach(function (s) { if (String(s.p) === at) { shift(s.p); shift(s.q); } });
      shift(d.nodes[id].p);
      if (fast) fast.dirty = true;
      d.edges.forEach(function (e) { if (e[3] === id) shift(e[0]); if (e[4] === id) shift(e[1]); });
    }
    function hover(id) {
      if (id === (d.hover != null ? d.hover : null)) return;
      d.hover = id; stage.style.cursor = id != null ? 'pointer' : 'grab';
      stage.title = id != null && current === 'webgl' ? d.nodes[id].tip : '';
      render();
    }

    var drag = null;
    stage.style.cursor = 'grab'; stage.style.touchAction = 'none';
    stage.addEventListener('pointerdown', function (e) {
      if (e.button || (e.target.closest && e.target.closest('button'))) return;
      var p = local(e);
      drag = { x: e.clientX, y: e.clientY, x0: e.clientX, y0: e.clientY, p: p, node: pick(p), moved: false };
      stage.setPointerCapture(e.pointerId);
    });
    stage.addEventListener('pointerup', function () {
      if (drag && !drag.moved) {  // a click: pin the node, or release the pinned one
        d.pinned = drag.node === d.pinned ? null : drag.node;
        d.hover = null; render();
      }
      drag = null;
    });
    stage.addEventListener('pointercancel', function () { drag = null; });
    stage.addEventListener('pointerleave', function () { if (!drag) hover(null); });
    stage.addEventListener('pointermove', function (e) {
      if (!drag) { hover(pick(local(e))); return; }
      if (!drag.moved && Math.hypot(e.clientX - drag.x0, e.clientY - drag.y0) < 4) return;
      drag.moved = true;
      if (drag.node != null) {
        var p = local(e);
        moveNode(drag.node, p[0] - drag.p[0], p[1] - drag.p[1]);
        drag.p = p; d.hover = drag.node; stage.style.cursor = 'grabbing'; render(); return;
      }
      cam.az += (e.clientX - drag.x) * 0.4;
      cam.el = Math.max(0, Math.min(90, cam.el + (e.clientY - drag.y) * 0.4));
      drag.x = e.clientX; drag.y = e.clientY; fit(d, cam, true); render();
    });
    onWindow(root, 'keydown', function (e) { if (e.key === 'Escape' && d.pinned != null) { d.pinned = null; render(); } });
    stage.addEventListener('wheel', function (e) { e.preventDefault(); zoom(Math.exp(-e.deltaY * 0.001)); }, { passive: false });

    use(mode === 'webgl' ? 'webgl' : 'svg');
  }

  window.GSP = { mount: mount };
})();
