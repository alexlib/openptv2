# Agent Instructions for OpenPTV

## Python Environment

Always use `uv` for Python package management. Do NOT use system python or pip directly.

### Commands

Instead of:
- `python` → use `uv run python` or activate the venv first
- `pip install` → use `uv pip install`
- `python -m pytest` → use `uv run pytest`

### Running Tests

```bash
uv run pytest tests/unit/test_trafo.py -v
```


### Virtual Environment

If the project has a `.venv` directory, activate it before running Python commands:
```bash
source .venv/bin/activate
```

Or use `uv run` to execute in the project context.

For any question about this codebase, call a Repowise tool first (get_answer for how/where/why questions, search_codebase for an identifier, get_context for callers or a file).