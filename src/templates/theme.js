// Theme button of the pages (Auto / Light / Dark). The choice is kept in the browser and wins over the theme the
// page was made with; an element whose data-theme differs from the page's own (an axis with its own theme) keeps it.
(function () {
  var KEY = 'gsp-theme', ORDER = ['auto', 'light', 'dark'], NAMES = { auto: 'Auto', light: 'Light', dark: 'Dark' };
  var root = document.documentElement, made = root.getAttribute('data-theme') || 'auto', choice = null, button = null;
  try { choice = localStorage.getItem(KEY); } catch (e) { /* no storage: the choice lasts until reload */ }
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
  function label() { button.textContent = 'Theme: ' + NAMES[choice || made]; }

  apply(root);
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
    button.title = 'Change the theme';
    if (!slot) button.style.cssText = 'position:fixed;top:12px;right:16px;z-index:10;font:12px system-ui,sans-serif;' +
      'padding:5px 10px;border-radius:6px;border:1px solid var(--line);background:var(--head-bg);color:var(--fg);cursor:pointer';
    button.onclick = function () {
      choice = ORDER[(ORDER.indexOf(choice || made) + 1) % ORDER.length];
      try { localStorage.setItem(KEY, choice); } catch (e) { /* see above */ }
      apply(root);
      label();
    };
    label();
    (slot || document.body).appendChild(button);
  }
  // after the other DOMContentLoaded handlers: one of them may make the place for the button
  document.addEventListener('DOMContentLoaded', function () { setTimeout(addButton); });
})();
