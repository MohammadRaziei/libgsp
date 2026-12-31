// The panel around a figure: a menu row, one tool row that acts on the selected axis, and a status bar that
// describes what was clicked. Figure::setNavbar() turns it off.
document.addEventListener('DOMContentLoaded', function () {
  var nav = document.getElementById('gsp-nav'), figure = document.querySelector('.figure');
  if (!nav || !figure) return;
  var cells = [].slice.call(figure.querySelectorAll(':scope > .axis')), selected = null, picked = false;
  document.body.classList.add('gsp-has-nav');

  function make(tag, parent, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    parent.appendChild(e);
    return e;
  }

  if (nav.getAttribute('data-menu')) {
    document.body.classList.add('gsp-has-menu');
    var menu = make('div', nav, 'gsp-row');
    if (nav.getAttribute('data-home')) make('a', menu, '', '\u2190 Figures').href = nav.getAttribute('data-home');
    make('strong', menu, 'gsp-title', document.title);
    var layout = make('select', menu);
    layout.setAttribute('aria-label', 'Layout');
    [['', 'Layout: as made'], ['gsp-side', 'Side by side'], ['gsp-stack', 'Stacked']].forEach(function (o) {
      make('option', layout, '', o[1]).value = o[0];
    });
    layout.onchange = function () {
      figure.classList.remove('gsp-side', 'gsp-stack');
      if (layout.value) figure.classList.add(layout.value);
      window.dispatchEvent(new Event('resize'));  // legends are placed again
    };
    var legend = make('button', menu);
    legend.innerHTML = '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" ' +
      'stroke-linecap="round" aria-hidden="true"><path d="M3 7h5M3 12h5M3 17h5M12 7h9M12 12h9M12 17h9"/></svg>';
    legend.title = 'Show or hide the legends';
    legend.setAttribute('aria-label', 'Legend');
    legend.type = 'button';
    legend.setAttribute('aria-pressed', 'true');
    legend.onclick = function () {
      var off = document.body.classList.toggle('gsp-no-legend');
      legend.setAttribute('aria-pressed', String(!off));
    };
    make('span', menu).setAttribute('data-gsp-theme-slot', '');
  }

  var tools = make('div', nav, 'gsp-row gsp-tools');
  var status = make('div', document.body, 'gsp-status');
  status.setAttribute('aria-live', 'polite');
  var hint = 'Click a node, edge or point to see its values (a still graph: hover)';

  function name(cell) {
    var h = cell.querySelector('.axis-header, [class*=title]');
    return (h && h.textContent.trim()) || 'Axis ' + (cells.indexOf(cell) + 1);
  }
  function show(title, rows) {
    status.textContent = '';
    make('strong', status, '', title);
    (rows || []).forEach(function (r) { make('span', status, '', r[0] + ': ' + r[1]); });
  }
  function fill() {  // the buttons stand for those of the selected axis's own (hidden) toolbar
    tools.textContent = '';
    var bar = selected && selected.querySelector('.gsp-bar');
    tools.hidden = !bar;  // no empty row for an axis without tools
    if (!bar) return;
    [].forEach.call(bar.querySelectorAll('button'), function (own) {
      var b = own.cloneNode(true);
      b.removeAttribute('style');
      b.title = own.title || own.getAttribute('aria-label') || '';
      b.onclick = function () {
        own.click();
        if (own.hasAttribute('aria-pressed')) b.setAttribute('aria-pressed', own.getAttribute('aria-pressed'));
        b.title = own.title;
      };
      tools.appendChild(b);
    });
  }
  function select(cell) {
    if (cell === selected) return;
    if (selected) selected.classList.remove('gsp-selected');
    selected = cell;
    picked = false;
    cell.classList.add('gsp-selected');
    fill();
    show(name(cell), [['tip', hint]]);
  }

  cells.forEach(function (cell) {
    cell.addEventListener('pointerdown', function () { select(cell); }, true);
    cell.addEventListener('gsp:select', function (e) {
      picked = !!e.detail;
      if (e.detail) show(name(cell) + ' \u203a ' + e.detail.title, e.detail.rows);
      else show(name(cell), [['tip', hint]]);
    });
    new MutationObserver(function () {  // a live update replaced the content of the axis
      if (cell !== selected) return;
      fill();
      if (picked) show(name(cell), [['updated', 'click again to read the new values']]);
      picked = false;
    }).observe(cell, { childList: true });
  });
  if (cells.length) select(cells[0]);
});
