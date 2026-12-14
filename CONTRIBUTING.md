# Contributing

Issues and pull requests are welcome at <https://github.com/mlops-pltf/runpod-llm>.

## Set up

```bash
git clone https://github.com/mlops-pltf/runpod-llm.git && cd runpod-llm
uv sync                     # creates .venv with the package (editable) and the dev tools
uv run runpod-llm --help    # or: .venv/bin/runpod-llm
```

## Test

```bash
uv run pytest
```

The tests fake every RunPod call, so they need no API key and cost nothing. Anything that creates or starts a
pod bills your RunPod balance: try it by hand and `runpod-llm down` afterwards.

## Docs

User documentation lives in `docs/` and is published to <https://runpod-llm.readthedocs.io/> on every push to
`main`. Preview it locally:

```bash
uv run --group docs mkdocs serve      # http://127.0.0.1:8000
```

Read the Docs builds with `fail_on_warning`, so a broken link fails the build. Keep the README short: it is
also the PyPI page.

## Release

1. Bump `__version__` in `src/runpod_llm/__init__.py`, add an entry to `CHANGELOG.md`, and commit.
2. Build and check:

   ```bash
   rm -rf dist && uv build
   ```

3. Upload (asks for a PyPI token, from pypi.org → Account settings → API tokens; or set `UV_PUBLISH_TOKEN`):

   ```bash
   uv publish
   ```

4. Tag the release and push the tag:

   ```bash
   git tag v<version> && git push origin v<version>
   ```
