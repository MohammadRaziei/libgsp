import React, {useState} from 'react';
import useBaseUrl from '@docusaurus/useBaseUrl';

/** A button that opens a page saved by libgsp (Figure.save_html) in an iframe. The page loads only when asked for. */
export default function Demo({src, title}: {src: string; title: string}) {
  const [open, setOpen] = useState(false);
  const url = useBaseUrl(src);
  return (
    <div className="demo">
      <button type="button" className="button button--primary button--lg" aria-expanded={open} onClick={() => setOpen(!open)}>
        {open ? 'Close the demo' : 'Open the demo'}
      </button>
      {open && (
        <>
          <iframe src={url} title={title} className="demo__frame" />
          <a href={url} target="_blank" rel="noopener noreferrer">Open in a new tab</a>
        </>
      )}
    </div>
  );
}
