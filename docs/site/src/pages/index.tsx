import type {ReactNode} from 'react';
import React, {useState} from 'react';
import Layout from '@theme/Layout';
import Link from '@docusaurus/Link';
import {Highlight, themes} from 'prism-react-renderer';
import languages from '@site/languages.json';
import snippets from '@site/src/generated/snippets.json';
import {useLang} from '@site/src/components/LangContext';
import GraphParticles from '@site/src/components/GraphParticles';
import Demo from '@site/src/components/Demo';
import styles from './index.module.css';

type Entry = {code: string; path: string; url: string};
const data = snippets as unknown as Record<string, {files: Record<string, Record<string, Entry>>}>;
const theme = {...themes.vsDark, plain: {...themes.vsDark.plain, backgroundColor: 'transparent', color: '#d7dde4'}};

function Install() {
  const [done, setDone] = useState(false);
  const copy = () => {
    navigator.clipboard?.writeText('pip install libgsp').then(() => {
      setDone(true);
      setTimeout(() => setDone(false), 1600);
    });
  };
  return (
    <button type="button" className={styles.install} onClick={copy} aria-label="Copy pip install libgsp">
      <span className={styles.prompt}>$</span> pip install libgsp
      <span className={styles.copy}>{done ? 'Copied' : 'Copy'}</span>
    </button>
  );
}

function CodeWindow() {
  const {lang, setLang} = useLang();
  const entry = data.quickstart?.files.main?.[lang] ?? data.quickstart?.files.main?.[languages[0].id];
  const known = languages.find((l) => l.id === lang) ?? languages[0];
  return (
    <div className={styles.window}>
      <div className={styles.bar}>
        <div role="tablist" aria-label="Language" className={styles.tabs}>
          {languages.map((l) => (
            <button key={l.id} type="button" role="tab" aria-selected={lang === l.id} className={styles.tab} onClick={() => setLang(l.id)}>
              {l.label}
            </button>
          ))}
        </div>
        <span className={styles.file}>{entry?.path.split('/').pop()}</span>
      </div>
      <Highlight theme={theme} code={(entry?.code ?? '').trimEnd().replace(/\n{3,}/g, '\n\n')} language={known.prism ?? 'python'}>
        {({tokens, getLineProps, getTokenProps}) => (
          <pre className={styles.code}>
            {tokens.map((line, i) => (
              <div key={i} {...getLineProps({line})}>
                {line.map((token, k) => (
                  <span key={k} {...getTokenProps({token})} />
                ))}
              </div>
            ))}
          </pre>
        )}
      </Highlight>
      <div className={styles.reply}>
        <span className={styles.replyIn}>$ ls out</span>
        <span className={styles.replyOut}>graph.svg</span>
      </div>
    </div>
  );
}

const ring = Array.from({length: 12}, (_, i) => [60 + 45 * Math.cos((i * Math.PI) / 6), 60 + 45 * Math.sin((i * Math.PI) / 6)]);
const grid = Array.from({length: 16}, (_, i) => [18 + 28 * (i % 4), 18 + 28 * Math.floor(i / 4)]);
const sensor = [[14, 30], [38, 12], [70, 22], [104, 16], [26, 60], [56, 48], [88, 52], [108, 78], [16, 98], [48, 86], [76, 100], [96, 108]];
const near = (pts: number[][], r: number) => pts.flatMap((a, i) => pts.flatMap((b, j) => (j > i && Math.hypot(a[0] - b[0], a[1] - b[1]) < r ? [[i, j]] : [])));
const features = [
  {title: 'Spectral analysis', text: 'Move signals between the vertex and spectral domains.', api: ['GraphFourierTransform', 'total_variation', 'dirichlet_energy'], to: '/docs/demos', wide: true},
  {title: 'Filtering', text: 'Smooth, denoise or split signals into bands.', api: ['Heat', 'MexicanHat', 'Meyer', 'Itersine'], to: '/docs/demos', wide: true},
  {title: 'Graphs', text: 'Start from your own edges or from a generator.', api: ['Graph', 'GraphGenerator'], to: '/docs/graphs'},
  {title: 'Graph learning', text: 'Infer a graph from measured signals.', api: ['learn_graph', 'stationarity_ratio', 'tcer']},
  {title: 'Save and load', text: 'Keep graphs and signals in files.', api: ['load_signals', 'save_signals'], to: '/docs/save-load'},
  {title: 'Visualization', text: 'Interactive figures, saved as HTML or SVG.', api: ['FigureManager', 'save_html', 'save_svg'], to: '/docs/demos'},
];

const dot = (x: number, y: number) => <circle key={`${x}-${y}`} cx={x} cy={y} r="3.5" fill="currentColor" stroke="none" />;

const glyphs: Record<string, ReactNode> = {
  'Spectral analysis': <path d="M6 34V8M14 34V16M22 34V22M30 34V27M38 34V30M46 34V32" />,
  'Filtering': <><path opacity="0.35" d="M2 22l5-12 5 20 5-24 5 26 5-18 5 14 5-16 5 18 4-10" /><path d="M2 26C14 26 16 10 26 10s12 16 24 16" /></>,
  'Graphs': <><path d="M8 30L20 8l16 8 8 16-22-2zM20 8l2 22M36 16L22 30" />{[[8,30],[20,8],[36,16],[44,32],[22,30]].map(([x,y]) => dot(x,y))}</>,
  'Graph learning': <><path d="M8 28L22 10l14 6" /><path strokeDasharray="3 4" d="M36 16l8 16M8 28l36 4" />{[[8,28],[22,10],[36,16],[44,32]].map(([x,y]) => dot(x,y))}</>,
  'Save and load': <path d="M12 4h18l8 8v24H12zM30 4v8h8M25 17v12M20 24l5 5 5-5" />,
  'Visualization': <><rect x="3" y="5" width="44" height="30" rx="3" /><path d="M11 28l10-12 9 7 9-11" />{[[11,28],[21,16],[30,23],[39,12]].map(([x,y]) => dot(x,y))}</>,
};

export default function Home() {
  return (
    <Layout title="Graph signal processing for Python and C++" description="Graphs, spectral analysis, learning and visualization from Python and C++.">
      <header className={styles.field}>
        <GraphParticles className={styles.canvas} />
        <div className={styles.lead}>
          <h1>Signals on graphs, from Python and C++.</h1>
          <p>Build graphs, filter and analyse the signals on them, and learn graphs from data. A C++17 core with Python bindings.</p>
          <div className={styles.actions}>
            <Link className={styles.primary} to="/docs/install">Get started</Link>
            <Link className={styles.ghost} to="/docs/">Read the docs</Link>
          </div>
          <Install />
        </div>
        <p className={styles.hint}>Move the pointer to pull the graph, click to add nodes.</p>
      </header>

      <main>
        <section className={styles.features} aria-labelledby="features-title">
          <h2 id="features-title">What is in the package</h2>
          <ul className={styles.grid}>
            {features.map((f) => (
              <li key={f.title} className={f.wide ? styles.wide : undefined}>
                <svg className={styles.glyph} viewBox="0 0 50 40" aria-hidden="true">{glyphs[f.title]}</svg>
                <h3>{f.to ? <Link to={f.to}>{f.title}</Link> : f.title}</h3>
                <p>{f.text}</p>
                <div className={styles.api}>{f.api.map((a) => <code key={a}>{a}</code>)}</div>
              </li>
            ))}
          </ul>
          <p>In the C++ library only, for now: signal reconstruction and graph reduction.</p>
        </section>
        <section className={styles.show}>
          <div>
            <h2>From edges to a picture</h2>
            <p>Build a graph, rank its nodes with PageRank and save a drawing where node size follows the rank.</p>
            <Link to="/docs/quickstart">Open the quickstart</Link>
          </div>
          <CodeWindow />
        </section>

        <section className={styles.live}>
          <h2>Analyse, filter and draw</h2>
          <p>Signals on graphs, a low-pass filter and the graph spectrum, all saved by libgsp. <Link to="/docs/demos">See the Python and C++ code</Link>.</p>
          <Demo />
        </section>
      </main>

      <footer className={styles.close}>
        <p>BSD-3-Clause licensed, built in the open.</p>
        <Link to="https://github.com/mohammadraziei/libgsp">Star it or open an issue on GitHub</Link>
      </footer>
    </Layout>
  );
}
