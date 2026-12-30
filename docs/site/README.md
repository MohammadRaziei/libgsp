# libgsp docs site

```bash
pip install .                # from the repository root
cd docs/site
npm install
npm start
```

A page's code lives in `examples/<topic>/<python|cpp>/main.<ext>`, with a `README.md` holding an `Inputs:` line. To add a page, add the example, `docs/<topic>.mdx` and its id in `sidebars.ts`, then run `python -m pytest tests/python/test_examples.py`.
