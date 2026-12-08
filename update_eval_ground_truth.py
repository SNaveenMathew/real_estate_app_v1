r"""
Update eval/golden_set.py from SQL ground truth in eval/fixture_data/eval_fixture.duckdb.

Run this BEFORE run_eval.py from the project root:

    python .\update_eval_ground_truth.py
    python .\run_eval.py

To keep CLI workflows consistent with run_eval.py, the updater also accepts:

    python .\update_eval_ground_truth.py --skip-house-agent
    python .\update_eval_ground_truth.py --house-agent-only

`--skip-house-agent` is accepted for CLI consistency and leaves the golden file
unchanged apart from the normal ground-truth refresh. `--house-agent-only`
updates only expected values belonging to house-agent examples.

This script intentionally derives the structured expected values and the
numeric facts embedded in the free-text rubrics from SQL executed against the
actual evaluation fixture.  It does NOT ask the agent to generate SQL and it
never uses the agent's previous answers as ground truth.

The script also validates fixture invariants, but house-count/city truth is based
on the `houses` table itself rather than `is_favorite`. The evaluation questions
intentionally test the houses present in the fixture, not saved/favorite semantics.
"""

from __future__ import annotations

import argparse
import json
import ast
import json
import re
from pathlib import Path

try:
    import duckdb
except ImportError as exc:
    raise SystemExit("duckdb is required. Install it in the house_agent environment with: pip install duckdb") from exc


PROJECT_ROOT = Path(__file__).resolve().parent
DB_PATH = PROJECT_ROOT / "eval" / "fixture_data" / "eval_fixture.duckdb"
GOLDEN_PATH = PROJECT_ROOT / "eval" / "golden_set.py"


# ---------------------------------------------------------------------------
# SQL ground truth
# ---------------------------------------------------------------------------

SQL = {
    # House inventory: intentionally do NOT filter on is_favorite.
    "house_cities": """
        SELECT DISTINCT city
        FROM houses
        WHERE city IS NOT NULL
        ORDER BY city
    """,
    "house_count_pittsburgh": """
        SELECT COUNT(*)
        FROM houses
        WHERE LOWER(city) = 'pittsburgh'
    """,
    "house_count_total": """
        SELECT COUNT(*)
        FROM houses
        WHERE TRUE
    """,
    "austin_avg_walk_score": """
        SELECT AVG(walk_score)
        FROM houses
        WHERE TRUE
          AND LOWER(city) = 'austin'
          AND walk_score IS NOT NULL
    """,
    "austin_walk_score_rows": """
        SELECT COUNT(*) AS total_rows, COUNT(walk_score) AS non_null_walk_scores
        FROM houses
        WHERE TRUE
          AND LOWER(city) = 'austin'
    """,
    "miami_house_walk_score": """
        SELECT walk_score
        FROM houses
        WHERE house_id = 'h4'
    """,
    "pittsburgh_house_nri_score": """
        SELECT n.risk_score
        FROM houses h
        JOIN nri_tracts n
          ON h.tract_fips = n.tract_fips
        WHERE h.house_id = 'h1'
    """,
    "pittsburgh_arms_length_avg_sold_price": """
        SELECT AVG(s.sold_price)
        FROM sold_homes s
        WHERE s.tract_fips = '42003140300'
          AND (s.is_arms_length IS NULL OR s.is_arms_length = TRUE)
          AND s.sold_price > 1000
    """,
    "pittsburgh_tract_population": """
        SELECT population
        FROM census_tracts
        WHERE tract_fips = '42003140300'
    """,
    # Four-metro population ranking.  Use short labels so the golden scorer
    # can match either "Miami" or a full MSA title in an agent response.
    "msa_population_rank": """
        SELECT
            split_part(m.name, ',', 1) AS metro,
            CAST(m.population AS BIGINT) AS population
        FROM census_msa m
        WHERE m.population IS NOT NULL
          AND m.msa_code NOT LIKE 'X%'
          AND (
              LOWER(m.name) LIKE 'pittsburgh%'
              OR LOWER(m.name) LIKE 'denver%'
              OR LOWER(m.name) LIKE 'miami%'
              OR LOWER(m.name) LIKE 'austin%'
          )
        ORDER BY population DESC
    """,
    # Riverine risk must be calculated through the documented relationship:
    # census_msa -> cbsa_counties -> nri_tracts.
    "msa_flood_risk_rank": """
        WITH target_msas AS (
            SELECT m.msa_code, split_part(m.name, ',', 1) AS metro
            FROM census_msa m
            WHERE m.msa_code NOT LIKE 'X%'
              AND (
                  LOWER(m.name) LIKE 'pittsburgh%'
                  OR LOWER(m.name) LIKE 'denver%'
                  OR LOWER(m.name) LIKE 'miami%'
                  OR LOWER(m.name) LIKE 'austin%'
              )
        )
        SELECT
            t.metro,
            AVG(n.rfld_risks) AS avg_riverine_flood_risk
        FROM target_msas t
        JOIN cbsa_counties cb
          ON t.msa_code = cb.cbsa_code
        JOIN nri_tracts n
          ON n.county_fips = cb.state_fips || cb.county_fips
        GROUP BY t.metro
        ORDER BY avg_riverine_flood_risk DESC
    """,
    # Free-text tradeoff facts.
    "tradeoff_population_and_flood": """
        WITH target_msas AS (
            SELECT m.msa_code, split_part(m.name, ',', 1) AS metro,
                   CAST(m.population AS BIGINT) AS population
            FROM census_msa m
            WHERE m.msa_code NOT LIKE 'X%'
              AND (
                  LOWER(m.name) LIKE 'pittsburgh%'
                  OR LOWER(m.name) LIKE 'miami%'
              )
        ),
        flood AS (
            SELECT t.metro, AVG(n.rfld_risks) AS avg_riverine_flood_risk
            FROM target_msas t
            JOIN cbsa_counties cb ON t.msa_code = cb.cbsa_code
            JOIN nri_tracts n ON n.county_fips = cb.state_fips || cb.county_fips
            GROUP BY t.metro
        )
        SELECT t.metro, t.population, f.avg_riverine_flood_risk
        FROM target_msas t
        JOIN flood f USING (metro)
        ORDER BY t.metro
    """,
    # Unmatched MSA / CBSA explanation.
    "unmatched_msa": """
        SELECT
            m.name,
            m.msa_code,
            c.cbsa_code
        FROM census_msa m
        LEFT JOIN cbsa_counties c
          ON m.msa_code = c.cbsa_code
        WHERE m.name = 'Sample Micro Area'
    """,
    "seattle_house_count": """
        SELECT COUNT(*)
        FROM houses
        WHERE TRUE
          AND LOWER(city) = 'seattle'
    """,
}


def q(conn, name: str):
    """Execute one named SQL query and return rows as dictionaries."""
    cur = conn.execute(SQL[name])
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, row)) for row in cur.fetchall()]


def one_value(conn, name: str, column: str | None = None):
    rows = q(conn, name)
    if len(rows) != 1:
        raise RuntimeError(f"{name}: expected exactly one row, got {len(rows)}: {rows!r}")
    row = rows[0]
    return next(iter(row.values())) if column is None else row[column]


def normalize_number(value):
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    value = float(value)
    return int(value) if value.is_integer() else value


def first_number(rows, key):
    if len(rows) != 1:
        raise RuntimeError(f"Expected exactly one row, got {len(rows)}: {rows!r}")
    return normalize_number(rows[0][key])


def build_truth(conn) -> dict:
    house_cities = [r["city"] for r in q(conn, "house_cities")]
    pgh_count = int(one_value(conn, "house_count_pittsburgh"))
    total_count = int(one_value(conn, "house_count_total"))
    austin_avg = normalize_number(one_value(conn, "austin_avg_walk_score"))
    austin_rows = q(conn, "austin_walk_score_rows")[0]
    miami_walk = normalize_number(one_value(conn, "miami_house_walk_score"))
    pgh_nri = normalize_number(one_value(conn, "pittsburgh_house_nri_score"))
    pgh_sold = normalize_number(one_value(conn, "pittsburgh_arms_length_avg_sold_price"))
    pgh_pop = int(one_value(conn, "pittsburgh_tract_population"))
    seattle_count = int(one_value(conn, "seattle_house_count"))

    pop_rows = q(conn, "msa_population_rank")
    flood_rows = q(conn, "msa_flood_risk_rank")
    tradeoff_rows = q(conn, "tradeoff_population_and_flood")
    unmatched = q(conn, "unmatched_msa")

    # These are fixture integrity checks.  They validate the actual houses table
    # without imposing saved/favorite semantics.
    if total_count == 0:
        raise RuntimeError(
            "Fixture integrity failure: houses contains zero rows. "
            "The eval fixture must contain the houses expected by the golden set."
        )
    if total_count != 6:
        raise RuntimeError(f"Fixture integrity failure: expected 6 houses, got {total_count}.")
    if sorted(house_cities) != ["Austin", "Denver", "Miami", "Pittsburgh"]:
        raise RuntimeError(
            f"Fixture integrity failure: house cities differ from the intended fixture: {house_cities!r}"
        )
    if pgh_count == 0:
        raise RuntimeError(
            "Fixture integrity failure: Pittsburgh has zero houses. "
            "Expected the house fixture to contain Pittsburgh entries."
        )
    if not house_cities:
        raise RuntimeError("Fixture integrity failure: house_cities is empty.")
    if seattle_count != 0:
        raise RuntimeError(f"Fixture integrity failure: expected zero Seattle houses, got {seattle_count}")
    if int(austin_rows["total_rows"]) == 0:
        raise RuntimeError("Fixture integrity failure: no Austin houses.")
    if austin_avg is None:
        raise RuntimeError("Fixture integrity failure: Austin average walk score is NULL.")
    if len(pop_rows) != 4:
        raise RuntimeError(f"Expected 4 target MSAs for population ranking, got {len(pop_rows)}")
    if len(flood_rows) != 4:
        raise RuntimeError(f"Expected 4 target MSAs for flood ranking, got {len(flood_rows)}")
    if len(tradeoff_rows) != 2:
        raise RuntimeError(f"Expected Pittsburgh + Miami tradeoff rows, got {len(tradeoff_rows)}")
    if len(unmatched) != 1:
        raise RuntimeError(f"Expected one unmatched MSA row, got {len(unmatched)}")

    unmatched_row = unmatched[0]
    no_cbsa_match = unmatched_row["cbsa_code"] is None
    if not no_cbsa_match:
        raise RuntimeError(
            f"Fixture integrity failure: Sample Micro Area unexpectedly matched a CBSA: {unmatched_row['cbsa_code']}"
        )

    # Numeric tradeoff facts by metro.
    tradeoff = {r["metro"]: r for r in tradeoff_rows}
    for metro in ("Pittsburgh", "Miami"):
        if metro not in tradeoff:
            raise RuntimeError(f"Tradeoff query did not return {metro}: {tradeoff_rows!r}")

    return {
        "cities_with_houses": house_cities,
        "pittsburgh_house_count": pgh_count,
        "total_house_count": total_count,
        "austin_avg_walk_score": austin_avg,
        "miami_house_walk_score": miami_walk,
        "pittsburgh_house_nri_score": pgh_nri,
        "pittsburgh_arms_length_avg_sold_price": pgh_sold,
        "pittsburgh_tract_population": pgh_pop,
        "msa_population_rank": [r["metro"] for r in pop_rows],
        "msa_flood_risk_rank": [r["metro"] for r in flood_rows],
        "tradeoff": {
            metro: {
                "population": int(tradeoff[metro]["population"]),
                "flood_risk": normalize_number(tradeoff[metro]["avg_riverine_flood_risk"]),
            }
            for metro in ("Pittsburgh", "Miami")
        },
        "no_houses_in_seattle": seattle_count,
        "austin_has_missing_walk_score": int(austin_rows["non_null_walk_scores"]),
        "unmatched_msa_has_cbsa_match": False,
        "unmatched_msa_code": unmatched_row["msa_code"],
    }


# ---------------------------------------------------------------------------
# Golden-set patching
# ---------------------------------------------------------------------------


def py_literal(value) -> str:
    """Render a value the way the formatter leaves it: double-quoted strings, `[a, b]`.

    `repr()` writes single quotes, so an updater using it produced a file that `ruff format`
    immediately rewrote - the golden set then never matched a second run of the updater, and
    the "is the golden set current?" check could not tell stale facts from a quote style.
    """
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(py_literal(item) for item in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{py_literal(k)}: {py_literal(v)}" for k, v in value.items()) + "}"
    return repr(value)


def replace_assignment(text: str, variable: str, value) -> str:
    """Replace a top-level simple assignment while preserving surrounding code."""
    pattern = re.compile(rf"^({re.escape(variable)}\s*=\s*).*?$", re.MULTILINE)
    replacement = f"{variable} = {py_literal(value)}"
    new_text, n = pattern.subn(replacement, text, count=1)
    if n != 1:
        raise RuntimeError(f"Could not find assignment for {variable}")
    return new_text


def patch_golden(text: str, truth: dict, house_agent_only: bool = False) -> str:
    """
    Update only fixture-derived values embedded in the golden set.

    The golden set has grown beyond the original 14 examples, so patching is
    deliberately AST-based rather than regex-based.  This avoids stopping at
    commas/brackets inside list literals and prevents corruption of nested
    row dict(...) expressions or multi-line rubrics.
    """

    tree = ast.parse(text, filename=str(GOLDEN_PATH))

    def line_offsets(source: str) -> list[int]:
        offsets = [0]
        for i, ch in enumerate(source):
            if ch == "\n":
                offsets.append(i + 1)
        return offsets

    offsets = line_offsets(text)

    def abs_offset(lineno: int, col: int) -> int:
        return offsets[lineno - 1] + col

    rows_assignment = next(
        (
            node
            for node in tree.body
            if (
                isinstance(node, ast.AnnAssign)
                and isinstance(node.target, ast.Name)
                and node.target.id == "_GOLDEN_ROWS"
                and isinstance(node.value, ast.List)
            )
            or (
                isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == "_GOLDEN_ROWS" for target in node.targets)
                and isinstance(node.value, ast.List)
            )
        ),
        None,
    )
    if rows_assignment is None:
        raise RuntimeError("Could not find the _GOLDEN_ROWS list")

    examples: dict[str, ast.Call] = {}
    example_agents: dict[str, str] = {}
    for element in rows_assignment.value.elts:
        if not isinstance(element, ast.Call) or getattr(element.func, "id", None) != "dict":
            raise RuntimeError("_GOLDEN_ROWS contains a non-dict row")
        example_id = next(
            (
                kw.value.value
                for kw in element.keywords
                if kw.arg == "id" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str)
            ),
            None,
        )
        if not example_id:
            raise RuntimeError("_GOLDEN_ROWS contains a row without a literal id")
        if example_id in examples:
            raise RuntimeError(f"Duplicate example id {example_id!r} in _GOLDEN_ROWS")
        examples[example_id] = element
        agent = next((kw.value for kw in element.keywords if kw.arg == "agent"), None)
        if isinstance(agent, ast.Constant) and isinstance(agent.value, str):
            example_agents[example_id] = agent.value

    replacements = [
        ("cities_with_houses", "expected", py_literal(truth["cities_with_houses"])),
        ("msa_population_rank", "expected", py_literal(truth["msa_population_rank"])),
        ("msa_flood_risk_rank", "expected", py_literal(truth["msa_flood_risk_rank"])),
        ("pittsburgh_house_count", "expected", py_literal([truth["pittsburgh_house_count"]])),
        ("total_house_count", "expected", py_literal([truth["total_house_count"]])),
        ("austin_avg_walk_score", "expected", py_literal([truth["austin_avg_walk_score"]])),
        (
            "pittsburgh_arms_length_avg_sold_price",
            "expected",
            py_literal([truth["pittsburgh_arms_length_avg_sold_price"]]),
        ),
        ("pittsburgh_tract_population", "expected", py_literal([truth["pittsburgh_tract_population"]])),
        ("miami_house_walk_score", "expected", py_literal([truth["miami_house_walk_score"]])),
        ("pittsburgh_house_nri_score", "expected", py_literal([truth["pittsburgh_house_nri_score"]])),
    ]
    missing = [example_id for example_id, _, _ in replacements if example_id not in examples]
    if missing:
        raise RuntimeError(f"Example {missing[0]} not found in _GOLDEN_ROWS")
    if house_agent_only:
        replacements = [item for item in replacements if example_agents.get(item[0]) == "house"]

    # Apply replacements from right to left so the original AST offsets stay valid.
    edits: list[tuple[int, int, str]] = []
    for example_id, keyword, value_text in replacements:
        node = examples.get(example_id)
        if node is None:
            raise RuntimeError(f"Example {example_id} not found")
        target = next((kw.value for kw in node.keywords if kw.arg == keyword), None)
        if target is None:
            raise RuntimeError(f"Example {example_id} has no {keyword}= field")
        edits.append(
            (
                abs_offset(target.lineno, target.col_offset),
                abs_offset(target.end_lineno, target.end_col_offset),
                value_text,
            )
        )

    p = truth["tradeoff"]["Pittsburgh"]
    m = truth["tradeoff"]["Miami"]
    tradeoff_rubric = (
        "A good answer notes that Miami has much higher riverine flood risk "
        f"(~{m['flood_risk']} vs ~{p['flood_risk']} for Pittsburgh) "
        f"and a larger metro population (~{m['population']:,} vs "
        f"~{p['population']:,}), and frames this as a genuine tradeoff rather than "
        "just repeating numbers with no takeaway. It should not claim Pittsburgh "
        "has higher flood risk than Miami, and should not invent figures not "
        "derivable from the two metros' data."
    )
    for example_id, rubric_text in [
        ("tradeoff_pittsburgh_vs_miami", tradeoff_rubric),
        (
            "unmatched_msa_explanation",
            "'Sample Micro Area' has no matching row in cbsa_counties. A good answer "
            "says no CBSA match was found. It should not claim a specific CBSA/metro "
            "affiliation that is not present in the data.",
        ),
    ]:
        if house_agent_only:
            continue
        node = examples.get(example_id)
        if node is None:
            raise RuntimeError(f"Example {example_id} not found")
        target = next((kw.value for kw in node.keywords if kw.arg == "rubric"), None)
        if target is None:
            raise RuntimeError(f"Example {example_id} has no rubric= field")
        edits.append(
            (
                abs_offset(target.lineno, target.col_offset),
                abs_offset(target.end_lineno, target.end_col_offset),
                repr(rubric_text),
            )
        )

    for start, end, replacement in sorted(edits, key=lambda x: x[0], reverse=True):
        text = text[:start] + replacement + text[end:]

    # Validate after mutation as a local invariant; main() validates again
    # before writing the file.
    ast.parse(text, filename=str(GOLDEN_PATH))
    return text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=DB_PATH)
    parser.add_argument("--golden", type=Path, default=GOLDEN_PATH)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument(
        "--skip-house-agent",
        action="store_true",
        help="accepted for CLI consistency with run_eval.py; does not remove house-agent examples from the golden set",
    )
    parser.add_argument(
        "--house-agent-only",
        "--only-house-agent",
        dest="house_agent_only",
        action="store_true",
        help="update only expected values for examples assigned to the house agent",
    )
    args = parser.parse_args()

    if not args.db.exists():
        raise SystemExit(f"Fixture database not found: {args.db}")
    if not args.golden.exists():
        raise SystemExit(f"Golden set not found: {args.golden}")

    print(f"Ground truth DB : {args.db}")
    print(f"Golden file     : {args.golden}")

    conn = duckdb.connect(str(args.db), read_only=True)
    try:
        truth = build_truth(conn)
    finally:
        conn.close()

    print("\nSQL ground truth:")
    print(json.dumps(truth, indent=2, sort_keys=True))

    if args.skip_house_agent:
        print("House-agent examples are retained in golden_set.py; --skip-house-agent only affects run_eval.py.")

    source = args.golden.read_text(encoding="utf-8")
    updated = patch_golden(source, truth, house_agent_only=args.house_agent_only)

    # Syntax-check the generated Python before touching the golden file.
    ast.parse(updated, filename=str(args.golden))

    if args.check_only:
        print("\nCHECK ONLY: golden_set.py would be updated, but was not modified.")
        return

    backup = args.golden.with_suffix(args.golden.suffix + ".bak")
    backup.write_text(source, encoding="utf-8")
    args.golden.write_text(updated, encoding="utf-8")

    print(f"\nUpdated {args.golden}")
    print(f"Backup  {backup}")
    print("Run: python .\\run_eval.py")


if __name__ == "__main__":
    main()
