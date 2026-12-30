import React from 'react';
import useBaseUrl from '@docusaurus/useBaseUrl';

/** The pages gsp.plot.FigureManager saved (examples/demos), all shown live, two related figures per row. */
const rows = [
  {tag: 'Signals', title: 'One signal, two styles', text: 'Draw a signal as stems over the graph, or as the color of each node.',
    figures: [[1, 'Stem signal'], [2, 'Node colors']]},
  {tag: 'Graphs', title: 'Undirected and directed', text: 'The same edges, with and without direction. Arrows appear when the graph is directed.',
    figures: [[3, 'Undirected'], [4, 'Directed']]},
  {tag: 'Analysis', title: 'Filter and spectrum', text: 'A heat-kernel filter smooths a noisy signal. The graph Fourier transform shows where its energy sits.',
    figures: [[5, 'Filtering'], [6, 'Spectrum']]},
] as const;

/** Inside a preview only the drawing is wanted: no heading, frame or legend. */
function strip(frame: HTMLIFrameElement) {
  const doc = frame.contentDocument;
  if (!doc) return;
  const style = doc.createElement('style');
  style.textContent = 'nav,h1,.gsp-status,.gsp-legend,.gsp-bar{display:none!important}body{padding:0!important;margin:0!important;overflow:hidden}.figure{padding:0!important;margin:0!important}.axis{border:0!important;box-shadow:none!important;outline:0!important}';
  doc.head.appendChild(style);
}

export default function Demo() {
  const base = useBaseUrl('img/examples/demos/');
  return (
    <div className="show">
      {rows.map((row) => (
        <div key={row.tag} className="show__row">
          <div className="show__figures">
            {row.figures.map(([n, label]) => (
              <figure key={n}>
                {/* the preview takes no pointer events, so the wheel scrolls the page; the button opens the live figure */}
                <iframe src={`${base}figure-${n}.html`} title={label} loading="lazy" tabIndex={-1}
                  ref={(f) => { if (f?.contentDocument?.readyState === 'complete') strip(f); }}
                  onLoad={(e) => strip(e.currentTarget)} />
                <figcaption>
                  <a className="button button--outline button--primary button--sm" href={`${base}figure-${n}.html`}
                    target="_blank" rel="noopener noreferrer">Open {label.toLowerCase()}</a>
                </figcaption>
              </figure>
            ))}
          </div>
          <div className="show__text">
            <span className="badge badge--primary">{row.tag}</span>
            <h3>{row.title}</h3>
            <p>{row.text}</p>
          </div>
        </div>
      ))}
      <a className="button button--primary button--lg" href={`${base}index.html`} target="_blank" rel="noopener noreferrer">
        Open the figure manager
      </a>
    </div>
  );
}
