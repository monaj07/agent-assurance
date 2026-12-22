# Engineering conventions

- Python 3.12, `uv`, `src/` layout. Two packages: `assure` (the harness, target-agnostic) and
  `pantrybell` (the first target). `assure` never imports `pantrybell` directly; it goes through
  `assure.target.load_target`.
- Type hints everywhere; Google-style docstrings with a short example on public functions.
- Plain Python over frameworks: dataclasses or Pydantic, small modules.
- Simple, clear code over optimised or clever code. Prefer a plain loop to a dense
  comprehension when the loop is easier to read.
- Helper code is marked with a `# UTILITY:` comment that says what it helps with, so the core
  logic of each module stands out.
- `uv run ruff check src tests`, `uv run ruff format src tests` and `uv run pytest` must pass.
  Tests never need Ollama: use `ScriptedModel` and an in-process MCP server.
- Hard requirements go in code (the shop or a guardrail), not only in a prompt, and every rule
  has a test that it rejects near misses.
- Golden cases are versioned with their suite. Changing a case's meaning means bumping the suite
  version; results from different suite versions are never compared.
- Everything about Pantrybell is fictional: no real brands, product data or personal data.
