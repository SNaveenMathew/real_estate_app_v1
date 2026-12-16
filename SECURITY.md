# Security policy

This is a local, single-owner application. It binds to `127.0.0.1` by default, stores its data in a local
DuckDB file, and calls no hosted model or data service at runtime. The policy below matches that deployment.

## Report a vulnerability

Open a private security advisory on the repository, or send the owner a direct message. Do not open a public
issue for a vulnerability that includes an exploit or a credential. Include the affected route or module, the
version (commit), and the smallest reproduction you can.

## Supported versions

Only the current `master` commit is supported. There are no maintenance branches.

## Secrets and token rotation

No API keys are required. The values that are secrets are the owner token (`OWNER_TOKEN` or the generated
`data/.owner_token`), the optional `CARTO_API_KEY`, and any key you add to `.env`. `.env` and `data/` are
git-ignored; never commit either.

Rotate a secret immediately when it may have been exposed (a screen share, a pasted log, a copied `.env`, or a
lost laptop):

1. **Owner token** — set a new value in `.env`, then delete `data/.owner_token`. Restart the app. Every open
   browser tab must paste the new token once in the Preferences panel. Old tokens stop working because the
   value is read at startup.
2. **Carto key** — replace it in `.env` and restart. It is used only for map tiles.
3. **GitHub credential** — revoke the token or session in GitHub settings and re-authenticate the local
   client. A push from an unknown machine is a rotation event even when the token was not printed.
4. **Model server** — the local llama-server has no API key; keep it bound to `127.0.0.1` and do not expose
   port 8080 or 8081 beyond this computer.

Rotate at least every 180 days, and after any change of owner.

## Branch protection and the single-owner exception

The repository has one maintainer, no second reviewer, and no organisation-level policy. Branch protection is
therefore **not** enabled on `master`; this is an explicit, recorded exception, not an oversight. The
compensating controls are:

- `master` is expected to receive changes through a pull request, not a direct push, except when the owner is
  the only person who can act and the change is a one-line documentation or dependency-pin fix.
- The `checks` job in `.github/workflows/ci.yml` must pass before merge. That job runs the 12 configured steps:
  dependency pins, Ruff, Ruff format, diagnostics hygiene, mypy, catalog lint, golden plan battery, generated
  docs, and `pytest tests eval/tests`, after checkout, Python setup and dependency installation.
- A red `checks` run is never merged and is never suppressed with `--admin` or a skip label.
- A security-relevant change (auth, guardrails, SQL validation, upload paths) is reviewed against this file
  before it is merged, even when the owner is the only reviewer.

If a second maintainer joins, enable the GitHub branch protection rule for `master`: require a pull request,
require the `checks` status, dismiss stale approvals, and block force pushes. Add that maintainer to
`.github/CODEOWNERS` at the same time.

## Data and privacy

The app stores personal data locally: saved houses, favorites, preference signals, chat history and uploaded
descriptions/photos. It does not collect telemetry and does not send those rows to a third party. The external
calls that remain are opt-in or documented: Nominatim geocoding, OSRM commute routing, map tiles, and data
source downloads. Sold-home and crime source files can contain personal fields; do not commit them, and keep
`data/` out of any backup that is not encrypted.

## Reporting a bug that is not a vulnerability

Use a normal issue and include the commit, the command, and the relevant log lines. Redact tokens and
addresses.
