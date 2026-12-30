import React, {useState} from 'react';
import Layout from '@theme/Layout';
import Link from '@docusaurus/Link';
import {Highlight, themes} from 'prism-react-renderer';
import languages from '@site/languages.json';
import snippets from '@site/src/generated/snippets.json';
import {useLang} from '@site/src/components/LangContext';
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

const facts = [
  {title: 'Sparse and dense graphs', text: 'Built on Eigen, with operators for both matrix kinds.', to: '/docs/graphs', cta: 'Build a graph'},
  {title: 'Python and C++, one library', text: 'The same C++17 core behind both APIs.', to: '/docs/quickstart', cta: 'Quickstart'},
  {title: 'Graph generators', text: 'Deterministic, random and point-cloud graphs through builder classes.', to: '/docs/generators', cta: 'Generate a graph'},
  {title: 'See your graphs', text: 'Static SVG pictures and interactive WebGL pages.', to: '/docs/quickstart', cta: 'Draw one'},
];

export default function Home() {
  return (
    <Layout title="Graph signal processing for Python and C++" description="Graphs, spectral analysis, learning and visualization from Python and C++.">
      <header className={styles.hero}>
        <div className={styles.heroText}>
          <h1>Signals on graphs, from Python and C++.</h1>
          <p>libgsp builds graphs, analyses signals on them and draws the result, with a C++17 core and Python bindings.</p>
          <div className={styles.actions}>
            <Link className={styles.primary} to="/docs/install">Get started</Link>
            <Link className={styles.secondary} to="/docs/">Read the docs</Link>
          </div>
          <Install />
        </div>
        <CodeWindow />
      </header>

      <main className={styles.facts}>
        {facts.map((f) => (
          <section key={f.title} className={styles.fact}>
            <h2>{f.title}</h2>
            <p>{f.text}</p>
            <Link to={f.to}>{f.cta}</Link>
          </section>
        ))}
      </main>

      <footer className={styles.close}>
        <p>BSD-3-Clause licensed, built in the open.</p>
        <Link to="https://github.com/mohammadraziei/libgsp">Star it or open an issue on GitHub</Link>
      </footer>
    </Layout>
  );
}
