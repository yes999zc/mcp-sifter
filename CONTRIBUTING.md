# Contributing to `mcp-sifter`

Thank you for your interest in improving `mcp-sifter`! Contributions—bug fixes, new MCP transport compatibility improvements, guard red-team test cases, and documentation refinements—are welcome.

## Development Setup

```bash
git clone https://github.com/yes999zc/mcp-sifter.git
cd mcp-sifter
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
```

For local neural retrieval (`BAAI/bge-m3`, `BAAI/bge-reranker-v2-m3`, and optional Apple Silicon MLX offline enrichment):

```bash
pip install -e ".[dev,neural]"
```

## Verification Checklist Before Opening a PR

1. **Unit tests pass on pure CPU**:
   ```bash
   pytest -v
   ```
2. **CLI smoke checks pass**:
   ```bash
   mcp-sifter --help
   mcp-sifter proxy --help
   ```
3. **Zero metric drift** (if you touch frozen benchmark JSONs under `docs/`):
   ```bash
   python3 scripts/sync_paper_macros.py
   python3 scripts/generate_charts.py
   ```
4. **No secrets, private endpoints, or large weights**: Never commit API keys, raw private MCP dumps, model weights, or local filesystem paths. For synthetic red-team credential fixtures in tests, assemble patterns dynamically so secret scanners are not triggered by raw token literals.
5. **Commit style**: Use concise [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `docs:`, `test:`, `chore:`).

## Reporting Bugs & Requesting Features

- Use the [Bug Report](https://github.com/yes999zc/mcp-sifter/issues/new?template=bug_report.yml) or [Feature Request](https://github.com/yes999zc/mcp-sifter/issues/new?template=feature_request.yml) issue templates.
- For security vulnerabilities or guard bypasses, follow [`SECURITY.md`](SECURITY.md).
- By submitting a pull request, you agree that your contributions will be licensed under the [Apache License 2.0](LICENSE).
