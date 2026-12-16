# Contributing

This repository has one owner. The short version of the process:

1. Branch from `master`.
2. Make the smallest change that satisfies the request. Follow the existing module boundaries; do not add a
   second way to do something the project already does.
3. Run the same gates CI runs: `python -m ruff check .`, `python -m ruff format --check .`,
   `python scripts/check_exception_hygiene.py`, `python -m mypy --config-file mypy.ini`, and
   `python -m pytest tests eval/tests -q`.
4. Open a pull request. The `checks` job must be green. Do not merge a red run.
5. Add a test for a behavior change. For an evaluation change, say which case contract changed and why in the
   pull request.

Never commit `.env`, `data/`, a generated token, or a private dataset. See `SECURITY.md` for token rotation
and the recorded single-owner exception to branch protection.
