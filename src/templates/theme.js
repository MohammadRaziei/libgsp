// Theme button of the pages (Auto / Light / Dark). The choice is kept in the browser and wins over the theme the
// page was made with; an element whose data-theme differs from the page's own (an axis with its own theme) keeps it.
(function () {
  var KEY = 'gsp-theme', ORDER = ['auto', 'light', 'dark'], NAMES = { auto: 'Auto', light: 'Light', dark: 'Dark' };
  var root = document.documentElement, made = root.getAttribute('data-theme') || 'auto', choice = null, button = null;
  var shared = location.protocol !== 'file:';  // saved pages may each get a storage of their own
  try { choice = localStorage.getItem(KEY); } catch (e) { shared = false; }
  // without a shared storage the choice travels in the links between the pages
  var carried = /^#theme=(auto|light|dark)$/.exec(location.hash);
  if (carried) {
    choice = carried[1];
    try { localStorage.setItem(KEY, choice); } catch (e) { /* see above */ }
    try { history.replaceState(null, '', location.href.split('#')[0]); } catch (e) { /* the hash stays */ }
  }
  document.addEventListener('click', function (e) {
    var link = !shared && choice && e.target.closest && e.target.closest('a[href]');
    if (link) link.hash = 'theme=' + choice;
  }, true);
  if (ORDER.indexOf(choice) < 0) choice = null;

  function set(el) {
    if (el.gspTheme === undefined) el.gspTheme = el === root ? made : el.getAttribute('data-theme');
    var t = el === root || el.gspTheme === made ? choice || el.gspTheme : el.gspTheme;
    if (el.getAttribute('data-theme') === t) return;
    el.setAttribute('data-theme', t);
    el.dispatchEvent(new CustomEvent('gsp:themechange'));  // canvases read the colors when they draw
  }
  function apply(node) {
    if (node.nodeType !== 1) return;
    if (node.hasAttribute('data-theme')) set(node);
    node.querySelectorAll('[data-theme]').forEach(set);
  }
  var ICONS = {  // half-filled circle, sun, moon
    auto: '<circle cx="12" cy="12" r="8"/><path d="M12 4a8 8 0 0 1 0 16z" fill="currentColor"/>',
    light: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M2 12h2M20 12h2M5 5l1.5 1.5M17.5 17.5 19 19M5 19l1.5-1.5M17.5 6.5 19 5"/>',
    dark: '<path d="M20 14.5A8 8 0 0 1 9.5 4 8 8 0 1 0 20 14.5z"/>'
  };
  function label() {
    var now = choice || made;
    button.innerHTML = '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" ' +
      'stroke-linecap="round" aria-hidden="true">' + ICONS[now] + '</svg>';
    button.title = 'Theme: ' + NAMES[now] + ' (click to change)';
    button.setAttribute('aria-label', 'Theme: ' + NAMES[now]);
  }

  apply(root);
  // chosen in another page of the same site: the previews of the figure manager follow it
  window.addEventListener('storage', function (e) {
    if (e.key !== KEY) return;
    choice = e.newValue;
    apply(root);
    if (button) label();
  });
  // The previews of the figure manager are told directly: not every browser lets frames share the storage
  // (pages opened from files, blocked storage).
  function tell(frame) {
    if (choice && frame.contentWindow) frame.contentWindow.postMessage({ gspTheme: choice }, '*');
  }
  document.addEventListener('load', function (e) { if (e.target.tagName === 'IFRAME') tell(e.target); }, true);
  window.addEventListener('message', function (e) {
    if (e.source !== window.parent || window.parent === window || !e.data || ORDER.indexOf(e.data.gspTheme) < 0) return;
    choice = e.data.gspTheme;
    try { localStorage.setItem(KEY, choice); } catch (err) { /* see above */ }  // pages opened from here match
    apply(root);
    if (button) label();
    [].forEach.call(document.querySelectorAll('iframe'), tell);
  });
  // axes parsed later, or replaced by a live update
  new MutationObserver(function (records) {
    if (choice) records.forEach(function (r) { r.addedNodes.forEach(apply); });
  }).observe(root, { childList: true, subtree: true });

  if (window.matchMedia) {
    var query = window.matchMedia('(prefers-color-scheme: dark)');
    if (query.addEventListener) query.addEventListener('change', function () {
      root.querySelectorAll('[data-theme=auto]').forEach(function (el) { el.dispatchEvent(new CustomEvent('gsp:themechange')); });
    });
  }

  function addButton() {
    var slot = document.querySelector('[data-gsp-theme-slot]');
    button = document.createElement('button');
    button.type = 'button';
    button.className = slot ? 'view-btn gsp-theme-btn' : 'gsp-theme-btn';
    if (!slot) button.style.cssText = 'position:fixed;top:12px;right:16px;z-index:10;font:12px system-ui,sans-serif;' +
      'padding:5px 10px;border-radius:6px;border:1px solid var(--line);background:var(--head-bg);color:var(--fg);cursor:pointer';
    button.onclick = function () {
      choice = ORDER[(ORDER.indexOf(choice || made) + 1) % ORDER.length];
      try { localStorage.setItem(KEY, choice); } catch (e) { /* see above */ }
      apply(root);
      label();
      [].forEach.call(document.querySelectorAll('iframe'), tell);
      // a page that embeds this one can follow: it gets {gspThemeChanged: 'auto' | 'light' | 'dark'}
      if (window.parent !== window) window.parent.postMessage({ gspThemeChanged: choice }, '*');
    };
    label();
    (slot || document.body).appendChild(button);
  }
  // after the other DOMContentLoaded handlers: one of them may make the place for the button
  document.addEventListener('DOMContentLoaded', function () { setTimeout(addButton); });
})();
