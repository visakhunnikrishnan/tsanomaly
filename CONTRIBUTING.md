# Contributing to tsanomaly

Thanks for your interest! Issues, discussions, and pull requests are all welcome.

## Development setup

```bash
git clone https://github.com/visakhunnikrishnan/tsanomaly.git
cd tsanomaly
python -m venv .venv && source .venv/bin/activate   # or `uv venv`
pip install -e ".[dev]"
```

Python 3.9+ works for development; CI tests 3.9-3.14 on Linux, macOS, and Windows.

## Checks

Run these before opening a PR - CI enforces all three:

```bash
ruff check src tests        # lint
mypy src                    # types (must be clean)
pytest                      # tests (~1 min)
pytest --cov=tsanomaly      # coverage (CI floor: 85%)
```

## Guidelines

- **Keep PRs small and focused** - one concern per PR, with tests for any
  behavior change.
- **Determinism is a feature**: the same data and configuration must always
  produce byte-identical results. Don't introduce wall-clock time, unseeded
  randomness, or ordering that depends on the environment into library code.
- **Comments** state constraints the code can't express - not what the next
  line does.
- **CHANGELOG.md**: if your change is visible to users, add one short line
  under `## Unreleased` describing the effect from the user's perspective.
  Internal/CI-only changes don't need an entry.
- **Examples data** is downloaded on first run and cached in `examples/data/`;
  never commit datasets.

## Releases

Maintainer-only: bump `version` in `pyproject.toml`, rename `## Unreleased`
to the version, merge, then push a `v*` tag - the release workflow tests,
builds, publishes to PyPI, and creates the GitHub release from the changelog.
