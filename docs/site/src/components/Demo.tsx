import React, {useCallback, useEffect, useRef} from 'react';
import {useColorMode} from '@docusaurus/theme-common';
import useBaseUrl from '@docusaurus/useBaseUrl';

/** A portfolio of the pages gsp.plot.FigureManager saved (examples/demos): every card is a live iframe. */
const rows = [
  {tag: 'Signals', title: 'One signal, two styles', text: 'Draw a signal as stems over the graph, or as the color of each node.',
    cards: [['figure-1', 'Stem signal'], ['figure-2', 'Node colors']]},
  {tag: 'Graphs', title: 'Undirected and directed', text: 'The same edges, with and without direction. Arrows appear when the graph is directed.',
    cards: [['figure-3', 'Undirected graph'], ['figure-4', 'Directed graph']]},
  {tag: 'Analysis', title: 'Filter and spectrum', text: 'A heat-kernel filter smooths a noisy signal. The graph Fourier transform shows where its energy sits.',
    cards: [['figure-5', 'Filtering'], ['figure-6', 'Spectrum']]},
  {tag: 'Overview', title: 'Figure manager', text: 'All the figures of one run, listed and searchable.',
    cards: [['index', 'Figure manager']]},
];

/** Hide the viewer's bars inside a card, and leave the wheel to the page (Ctrl + wheel still zooms the figure). */
function prepare(frame: HTMLIFrameElement) {
  const doc = frame.contentDocument;
  const win = frame.contentWindow;
  if (!doc || !win || doc.getElementById('card-style')) return;
  const style = doc.createElement('style');
  style.id = 'card-style';
  style.textContent =
    '.gsp-has-nav>nav,.gsp-has-nav>h1,.gsp-status{display:none!important}' +
    '.gsp-has-nav{padding:0!important;margin:0!important;overflow:hidden!important}html:has(>.gsp-has-nav){overflow:hidden}' +
    '.gsp-has-nav .figure{padding:0!important;margin:0!important}' +
    '.gsp-has-nav .axis{border:0!important;box-shadow:none!important;outline:0!important}';
  doc.head.appendChild(style);
  win.addEventListener('wheel', (e) => { if (!e.ctrlKey) e.stopPropagation(); }, {capture: true});
}

/**
 * One theme for the site and the pages in the cards, both ways. The site's switch tells every frame; the switch of a page
 * in a card (the figure manager) reports back and the site follows. `auto` there means the system's theme.
 */
function useThemeSync() {
  const {colorMode, setColorMode} = useColorMode();
  const ref = useRef<HTMLDivElement>(null);
  const auto = useRef(false);
  const system = () => (window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');

  const tell = useCallback((frame: HTMLIFrameElement) => {
    const theme = auto.current && colorMode === system() ? 'auto' : colorMode;
    frame.contentWindow?.postMessage({gspTheme: theme}, '*');
  }, [colorMode]);
  const tellAll = useCallback(() => ref.current?.querySelectorAll('iframe').forEach(tell), [tell]);

  useEffect(() => {
    tellAll();
    const listen = (e: MessageEvent) => {
      const theme = e.data?.gspThemeChanged;
      const frames = Array.from(ref.current?.querySelectorAll('iframe') ?? []);
      if (!['auto', 'light', 'dark'].includes(theme) || !frames.some((f) => f.contentWindow === e.source)) return;
      auto.current = theme === 'auto';
      const mode = theme === 'auto' ? system() : theme;
      if (mode === colorMode) tellAll();  // the site does not change, the other cards still may
      else setColorMode(mode);
    };
    window.addEventListener('message', listen);
    return () => window.removeEventListener('message', listen);
  }, [colorMode, setColorMode, tellAll]);

  return {ref, tell};
}

export default function Demo() {
  const base = useBaseUrl('img/examples/demos/');
  const root = useThemeSync();
  return (
    <div className="zigs" ref={root.ref}>
      {rows.map((row) => (
        <div key={row.tag} className="zig">
          <div className="zig__figures">
            {row.cards.map(([page, title]) => (
              <article key={page} className={page === 'index' ? 'card-demo card-demo--mini' : 'card-demo'}>
            <iframe src={`${base}${page}.html`} title={title} loading="lazy"
              ref={(f) => { if (f?.contentDocument?.readyState === 'complete' && f.contentDocument.body?.childElementCount) prepare(f); }}
              onLoad={(e) => { prepare(e.currentTarget); root.tell(e.currentTarget); }} />
            <div className="card-demo__drawer">
              <div>
                <strong>{title}</strong>
              </div>
              <a href={`${base}${page}.html`} target="_blank" rel="noopener noreferrer" aria-label={`Open ${title}`} title="Open in a new tab">
                <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
                  <path d="M7 17 17 7M9 7h8v8" />
                </svg>
              </a>
            </div>
            <span className="card-demo__hint" aria-hidden="true">+</span>
          </article>
            ))}
          </div>
          <div className="zig__text">
            <span className="badge badge--primary">{row.tag}</span>
            <h3>{row.title}</h3>
            <p>{row.text}</p>
          </div>
        </div>
      ))}
    </div>
  );
}
