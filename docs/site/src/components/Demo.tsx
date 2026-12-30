import React, {useState} from 'react';
import useBaseUrl from '@docusaurus/useBaseUrl';

/** The pages gsp.plot.FigureManager saved (examples/demos): the index and each figure, opened in an iframe on request. */
const pages = [
  ['index', 'Figure manager'],
  ['figure-1', 'Stem signal'],
  ['figure-2', 'Node colors'],
  ['figure-3', 'Undirected'],
  ['figure-4', 'Directed'],
  ['figure-5', 'Filtering'],
  ['figure-6', 'Spectrum'],
];

export default function Demo() {
  const [page, setPage] = useState<string | null>(null);
  const base = useBaseUrl('img/examples/demos/');
  return (
    <div className="demo">
      <div className="demo__tabs">
        {pages.map(([id, label]) => (
          <button key={id} type="button" aria-pressed={page === id} onClick={() => setPage(page === id ? null : id)}
            className={`button button--sm button--primary ${page === id ? '' : 'button--outline'}`}>
            {label}
          </button>
        ))}
      </div>
      {page && (
        <>
          <iframe key={page} src={`${base}${page}.html`} title={pages.find(([id]) => id === page)?.[1]} className="demo__frame" />
          <a href={`${base}${page}.html`} target="_blank" rel="noopener noreferrer">Open in a new tab</a>
        </>
      )}
    </div>
  );
}
