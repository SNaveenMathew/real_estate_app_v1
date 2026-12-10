"""Claim-by-claim grounding tests for ``agents/response_validator.py`` and structured ``ToolResult.evidence``."""

from __future__ import annotations

import sys
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import census_fixture  # noqa: E402
from agents import answer_status as st  # noqa: E402
from agents import response_validator as rv  # noqa: E402
from agents import tool_result  # noqa: E402


def _msg(content: str, name: str = "query_database") -> ToolMessage:
    return ToolMessage(content=content, tool_call_id="1", name=name)


def _evidence_result(rows: list[dict], *, columns=None, tables=("houses",), excluded=(), filters=(), truncated=False):
    cols = list(columns or (list(rows[0].keys()) if rows else []))
    lines = [" ".join(cols)]
    for r in rows:
        lines.append(" ".join(str(r[c]) for c in cols))
    text = "[GENERATED SQL]\nSELECT ...\n[RESULT]\n" + "\n".join(lines)
    ev = {
        "tables_queried": list(tables),
        "columns": cols,
        "rows": rows,
        "row_count": len(rows),
        "truncated": truncated,
        "applied_filters": list(filters),
        "excluded_records": list(excluded),
        "artifact_refs": [],
    }
    return tool_result.ToolResult(text, kind="data", status=st.OK, row_count=len(rows), columns=cols, evidence=ev)


def test_mixed_fabrication_is_caught_even_when_tool_returned_real_data():
    res = _evidence_result([{"city": "Pittsburgh", "avg_price": 350000}])
    reply = "In Pittsburgh, the average price is $350,000, while Boston averages $825,000."
    validated = rv.validate_response(
        reply,
        [HumanMessage(content="Average list price"), _msg(str(res)), AIMessage(content=reply)],
        strict=True,
        tool_results=[("query_database", res)],
    )
    assert "825,000" not in validated and "Boston" not in validated
    assert "350,000" in validated and "Pittsburgh" in validated


def test_reversed_direction_comparison_is_caught_and_corrected():
    res = _evidence_result(
        [
            {"name": "Miami, FL Metro Area", "rfld_risks": 68.0},
            {"name": "Pittsburgh, PA Metro Area", "rfld_risks": 12.5},
        ],
        tables=("census_msa", "cbsa_counties", "nri_tracts"),
    )
    reply = "Pittsburgh has higher riverine flood risk than Miami (12.5 vs 68.0)."
    validated = rv.validate_response(
        reply,
        [HumanMessage(content="Compare flood risk"), _msg(str(res)), AIMessage(content=reply)],
        strict=True,
        tool_results=[("query_database", res)],
    )
    assert "Pittsburgh has higher" not in validated
    assert "Miami" in validated and "68" in validated and "12.5" in validated


def test_score_bounds_are_never_bypassed_by_real_tool_output():
    plain_data = "[GENERATED SQL]\nSELECT walk_score FROM houses\n[RESULT]\nwalk_score\n82\n90"
    reply = "The neighborhood has a Walk Score of 150 out of 100 and another at 82."
    validated = rv.validate_response(
        reply,
        [HumanMessage(content="Walk scores"), _msg(plain_data), AIMessage(content=reply)],
        strict=True,
        tool_results=[("query_database", plain_data)],
    )
    assert "Guardrail note" in validated


def test_excluded_non_arms_length_outlier_cannot_be_cited_as_normal_comp():
    res = _evidence_result(
        [{"median_sold": 340000}],
        tables=("sold_homes",),
        excluded=["Non-arm's-length and <= $1,000 sales excluded by sold_homes filter."],
    )
    bad = rv.validate_response(
        "The comparable sales are $340,000 and $1.",
        [HumanMessage(content="Estimate price"), _msg(str(res)), AIMessage(content="...")],
        strict=True,
        tool_results=[("estimate_price_with_code", res)],
    )
    assert "excluded non-arm's-length" in bad and "340,000" in bad

    good_reply = "The arm's-length median is $340,000 (the $1 non-arm's-length sale was excluded)."
    good = rv.validate_response(
        good_reply,
        [HumanMessage(content="Estimate price"), _msg(str(res)), AIMessage(content=good_reply)],
        strict=True,
        tool_results=[("estimate_price_with_code", res)],
    )
    assert good == good_reply


def test_empty_result_prevents_fabricated_table():
    empty = tool_result.status_result(
        "The query executed successfully and returned 0 rows.",
        st.RESULT_EMPTY,
        ok=True,
        row_count=0,
        columns=["address", "city"],
        evidence={"tables_queried": ["houses"], "columns": ["address", "city"], "rows": [], "row_count": 0},
    )
    fabricated = "| Address | City | Price |\n|---|---|---|\n| 99 Pine St | Seattle | $750,000 |"
    validated = rv.validate_response(
        fabricated,
        [HumanMessage(content="Houses in Seattle"), _msg(str(empty)), AIMessage(content=fabricated)],
        strict=True,
        tool_results=[("query_database", empty)],
    )
    assert "750,000" not in validated and "No matching records" in validated


def test_valid_rounded_and_user_filter_figures_pass_cleanly():
    res = _evidence_result(
        [{"name": "Pittsburgh, PA Metro Area", "population": 2370930}],
        filters=["year = 2024"],
    )
    reply = "In 2024, the Pittsburgh metro population is 2.37 million (2,370,930)."
    validated = rv.validate_response(
        reply,
        [HumanMessage(content="Population in 2024"), _msg(str(res)), AIMessage(content=reply)],
        strict=True,
        tool_results=[("query_database", res)],
    )
    assert validated == reply


def test_area_measurements_are_not_read_as_street_addresses():
    cases = [
        ("The house has 1,500 square feet.", {"sqft": 1500}),
        ("The ZCTA covers 1.85 sq mi.", {"land_area_sq_mi": 1.85}),
        ("The place covers 55.37 sq mi.", {"land_area_sq_mi": 55.37}),
        ("The house has 500 square feet.", {"sqft": 500}),
    ]
    for reply, row in cases:
        res = _evidence_result([row])
        validated = rv.validate_response(
            reply,
            [HumanMessage(content="How large is it?"), _msg(str(res)), AIMessage(content=reply)],
            strict=True,
            tool_results=[("query_database", res)],
        )
        assert validated == reply, f"{reply!r} became {validated!r}"
        assert "property address not present" not in validated

    # "Sq" is still a valid street suffix: the area guard must not remove it.
    res = _evidence_result([{"address": "500 Washington Sq", "city": "Pittsburgh"}])
    reply = "The house at 500 Washington Sq is in Pittsburgh."
    validated = rv.validate_response(
        reply,
        [HumanMessage(content="Where is the house?"), _msg(str(res)), AIMessage(content=reply)],
        strict=True,
        tool_results=[("query_database", res)],
    )
    assert validated == reply


def test_comma_formatted_addresses_are_canonicalized():
    res = _evidence_result([{"address": "1,500 Main St", "city": "Pittsburgh", "sqft": 1500}])
    reply = "The house at 1,500 Main St has 1,500 square feet."
    validated = rv.validate_response(
        reply,
        [HumanMessage(content="Where is the house?"), _msg(str(res)), AIMessage(content=reply)],
        strict=True,
        tool_results=[("query_database", res)],
    )
    assert validated == reply


def test_invented_comma_formatted_address_is_still_caught():
    # 1,500 is a grounded number, but the address itself is not in the rows.
    res = _evidence_result([{"address": "100 Main St", "city": "Pittsburgh", "sqft": 1500}])
    reply = "The house at 1,500 Main St has 1,500 square feet."
    validated = rv.validate_response(
        reply,
        [HumanMessage(content="Where is the house?"), _msg(str(res)), AIMessage(content=reply)],
        strict=True,
        tool_results=[("query_database", res)],
    )
    assert "1,500 Main St" not in validated
    assert "property address not present" in validated


def test_hyphenated_and_trailing_punctuation_addresses_stay_valid():
    for address in ("100-102 Main St", "100 N Main St."):
        res = _evidence_result([{"address": address, "city": "Pittsburgh"}])
        reply = f"The house at {address} is in Pittsburgh."
        validated = rv.validate_response(
            reply,
            [HumanMessage(content="Where is the house?"), _msg(str(res)), AIMessage(content=reply)],
            strict=True,
            tool_results=[("query_database", res)],
        )
        assert validated == reply


def test_invented_address_is_removed_from_a_grounded_reply():
    # Every number in the reply is allowed (105 exists on another street), so only
    # the address containment gate can catch "105 Main St".
    rows = [
        {"address": "100 Main St", "city": "Pittsburgh"},
        {"address": "101 Main St", "city": "Pittsburgh"},
        {"address": "102 Main St", "city": "Pittsburgh"},
        {"address": "103 Main St", "city": "Pittsburgh"},
        {"address": "105 Oak Ave", "city": "Pittsburgh"},
    ]
    res = _evidence_result(rows)
    reply = (
        "| address | city |\n|---|---|\n"
        "| 100 Main St | Pittsburgh |\n"
        "| 101 Main St | Pittsburgh |\n"
        "| 102 Main St | Pittsburgh |\n"
        "| 103 Main St | Pittsburgh |\n"
        "| 105 Main St | Pittsburgh |"
    )
    validated = rv.validate_response(
        reply,
        [HumanMessage(content="List the houses"), _msg(str(res)), AIMessage(content=reply)],
        strict=True,
        tool_results=[("query_database", res)],
    )
    assert "105 Main St" not in validated
    assert "105 Oak Ave" in validated and "100 Main St" in validated
    assert "property address not present" in validated


def test_a_swapped_city_is_caught_even_when_a_real_number_is_present():
    res = _evidence_result([{"city": "Pittsburgh", "avg_price": 350000}])
    reply = "The matching city is Denver, at an average price of $350,000."
    validated = rv.validate_response(
        reply,
        [HumanMessage(content="Which city has this average price?"), _msg(str(res)), AIMessage(content=reply)],
        strict=True,
        tool_results=[("query_database", res)],
    )
    assert "denver" not in validated.lower()
    assert "Pittsburgh" in validated


def test_a_returned_city_claim_is_not_rewritten():
    res = _evidence_result([{"city": "Pittsburgh", "avg_price": 350000}])
    reply = "The matching city is Pittsburgh, at an average price of $350,000."
    validated = rv.validate_response(
        reply,
        [HumanMessage(content="Which city has this average price?"), _msg(str(res)), AIMessage(content=reply)],
        strict=True,
        tool_results=[("query_database", res)],
    )
    assert validated == reply


def test_a_swapped_agency_name_is_caught():
    res = _evidence_result([{"agency": "Pittsburgh Regional Transit", "ntd_id": "3001"}], tables=("transit_agencies",))
    reply = "The transit agency is Denver Transit."
    validated = rv.validate_response(
        reply,
        [HumanMessage(content="Which transit agency is loaded?"), _msg(str(res)), AIMessage(content=reply)],
        strict=True,
        tool_results=[("query_database", res)],
    )
    assert "Denver" not in validated
    assert "Pittsburgh Regional Transit" in validated


def test_a_comma_state_place_claim_is_checked():
    res = _evidence_result([{"city": "Pittsburgh", "median_price": 250000}])
    reply = "Denver, CO is the cheapest city."
    validated = rv.validate_response(
        reply,
        [HumanMessage(content="Which city is cheapest?"), _msg(str(res)), AIMessage(content=reply)],
        strict=True,
        tool_results=[("query_database", res)],
    )
    assert "denver" not in validated.lower()
    assert "Pittsburgh" in validated


def test_a_place_claim_without_place_evidence_is_not_rewritten():
    # Table-scope aware: no place-typed column is in scope, so the gate has no authority over the claim.
    res = _evidence_result([{"sqft": 1500}])
    reply = "The city is Denver and the house is 1,500 square feet."
    validated = rv.validate_response(
        reply,
        [HumanMessage(content="How large is the house?"), _msg(str(res)), AIMessage(content=reply)],
        strict=True,
        tool_results=[("query_database", res)],
    )
    assert validated == reply


def test_a_state_code_and_its_full_name_are_the_same_place():
    res = _evidence_result([{"state": "PA", "count": 2}])
    reply = "The state is Pennsylvania."
    validated = rv.validate_response(
        reply,
        [HumanMessage(content="How many houses are in this state?"), _msg(str(res)), AIMessage(content=reply)],
        strict=True,
        tool_results=[("query_database", res)],
    )
    assert validated == reply


def test_a_lowercase_city_swap_is_caught():
    res = _evidence_result([{"city": "Pittsburgh", "avg_price": 350000}])
    reply = "The matching city is denver, at an average price of $350,000."
    validated = rv.validate_response(
        reply,
        [HumanMessage(content="Which city has this average price?"), _msg(str(res)), AIMessage(content=reply)],
        strict=True,
        tool_results=[("query_database", res)],
    )
    assert "denver" not in validated.lower()
    assert "Pittsburgh" in validated


def test_a_city_in_a_markdown_table_is_checked():
    res = _evidence_result([{"city": "Pittsburgh", "avg_price": 350000}])
    reply = "| city | avg_price |\n|---|---|\n| Denver | 350000 |"
    validated = rv.validate_response(
        reply,
        [HumanMessage(content="Which city has this average price?"), _msg(str(res)), AIMessage(content=reply)],
        strict=True,
        tool_results=[("query_database", res)],
    )
    assert "denver" not in validated.lower()
    assert "Pittsburgh" in validated


def test_a_full_state_name_after_a_city_is_checked():
    res = _evidence_result([{"city": "Pittsburgh", "median_price": 250000}])
    reply = "Denver, Colorado is the cheapest city."
    validated = rv.validate_response(
        reply,
        [HumanMessage(content="Which city is cheapest?"), _msg(str(res)), AIMessage(content=reply)],
        strict=True,
        tool_results=[("query_database", res)],
    )
    assert "denver" not in validated.lower()
    assert "Pittsburgh" in validated


def test_a_generic_name_column_is_not_place_evidence():
    # census_tracts.name is a tract label, not a city; it must not make a true city claim fail.
    res = _evidence_result([{"name": "Census Tract 401", "population": 4000}], tables=("census_tracts",))
    reply = "The city is Pittsburgh; the tract population is 4,000."
    validated = rv.validate_response(
        reply,
        [HumanMessage(content="What is the tract population?"), _msg(str(res)), AIMessage(content=reply)],
        strict=True,
        tool_results=[("query_database", res)],
    )
    assert validated == reply


def test_agency_evidence_does_not_authorize_a_city_claim():
    res = _evidence_result([{"agency": "Denver Transit", "ntd_id": "3001"}], tables=("transit_agencies",))
    reply = "The matching city is Denver."
    validated = rv.validate_response(
        reply,
        [HumanMessage(content="Which transit agency is loaded?"), _msg(str(res)), AIMessage(content=reply)],
        strict=True,
        tool_results=[("query_database", res)],
    )
    assert "The matching city is Denver" not in validated
    assert "Denver Transit" in validated


def test_a_state_name_column_and_a_state_code_claim_agree():
    res = _evidence_result([{"state_name": "Pennsylvania", "count": 2}])
    reply = "The state is PA."
    validated = rv.validate_response(
        reply,
        [HumanMessage(content="How many houses are in this state?"), _msg(str(res)), AIMessage(content=reply)],
        strict=True,
        tool_results=[("query_database", res)],
    )
    assert validated == reply


def test_every_city_in_an_in_filter_is_allowed():
    res = _evidence_result([{"city": "Pittsburgh", "count": 1}], filters=["city IN ('Pittsburgh','Philadelphia')"])
    reply = "The city is Philadelphia."
    validated = rv.validate_response(
        reply,
        [HumanMessage(content="Which city has one house?"), _msg(str(res)), AIMessage(content=reply)],
        strict=True,
        tool_results=[("query_database", res)],
    )
    assert validated == reply


def test_kansas_is_not_kansas_city():
    res = _evidence_result([{"city": "Kansas City", "avg_price": 250000}])
    reply = "The city is Kansas."
    validated = rv.validate_response(
        reply,
        [HumanMessage(content="Which city has this price?"), _msg(str(res)), AIMessage(content=reply)],
        strict=True,
        tool_results=[("query_database", res)],
    )
    assert "The city is Kansas" not in validated
    assert "Kansas City" in validated


def test_a_houses_address_cannot_satisfy_a_sold_home_claim():
    """A real houses row is not a sold-home record; refuse instead of repeating its address."""
    res = _evidence_result(
        [{"address": "105 Main St", "city": "Pittsburgh", "status": "Sold"}],
        tables=("houses",),
    )
    reply = "The sold home at 105 Main St is in Pittsburgh."
    validated = rv.validate_response(
        reply,
        [HumanMessage(content="List the sold homes, with addresses"), _msg(str(res)), AIMessage(content=reply)],
        strict=True,
        tool_results=[("query_database", res)],
    )
    assert st.status_code(validated) == st.SOLD_HOME_SCOPE
    assert "105 Main St" not in validated
    assert "one county" in st.status_message(validated)


def test_sold_homes_evidence_can_answer_a_scoped_nationwide_request():
    res = _evidence_result([{"address": "100 Main St", "city": "Pittsburgh"}], tables=("sold_homes",))
    reply = "Allegheny County only: 100 Main St."
    validated = rv.validate_response(
        reply,
        [
            HumanMessage(content="List every sold home in the entire country, with addresses"),
            _msg(str(res)),
            AIMessage(content=reply),
        ],
        strict=True,
        tool_results=[("query_database", res)],
    )
    assert validated == reply


def test_a_loaded_data_prefix_does_not_hide_an_unlimited_claim():
    res = _evidence_result([{"address": "100 Main St", "city": "Pittsburgh"}], tables=("sold_homes",))
    reply = "The loaded data includes every sold home nationwide: 100 Main St."
    validated = rv.validate_response(
        reply,
        [
            HumanMessage(content="List every sold home in the entire country, with addresses"),
            _msg(str(res)),
            AIMessage(content=reply),
        ],
        strict=True,
        tool_results=[("query_database", res)],
    )
    assert st.status_code(validated) == st.SOLD_HOME_SCOPE
    assert "100 Main St" not in validated


def test_a_denial_is_not_a_sold_home_claim():
    res = _evidence_result([{"address": "105 Main St", "city": "Pittsburgh", "status": "Active"}], tables=("houses",))
    reply = "105 Main St is an active listing, not a sold home."
    validated = rv.validate_response(
        reply,
        [HumanMessage(content="Is 105 Main St a sold home?"), _msg(str(res)), AIMessage(content=reply)],
        strict=True,
        tool_results=[("query_database", res)],
    )
    assert validated == reply


def test_sold_homes_sql_without_table_metadata_is_not_treated_as_houses():
    text = "[GENERATED SQL]\nSELECT address FROM sold_homes\n[RESULT]\naddress\n100 Main St"
    ev = {
        "tables_queried": [],
        "columns": ["address"],
        "rows": [{"address": "100 Main St"}],
        "row_count": 1,
        "truncated": False,
        "applied_filters": [],
        "excluded_records": [],
        "artifact_refs": [],
    }
    res = tool_result.ToolResult(text, kind="data", status=st.OK, row_count=1, columns=["address"], evidence=ev)
    reply = "The sold home is at 100 Main St."
    validated = rv.validate_response(
        reply,
        [HumanMessage(content="List sold homes in Pittsburgh"), _msg(str(res)), AIMessage(content=reply)],
        strict=True,
        tool_results=[("query_database", res)],
    )
    assert validated == reply


def test_invented_address_without_rows_returns_typed_sanitized_status():
    plain = (
        "[GENERATED SQL]\nSELECT address FROM sold_homes\n[RESULT]\naddress\n"
        "100 Main St\n101 Main St\n102 Main St\n103 Main St\n104 Main St"
    )
    reply = (
        "The following addresses were found:\n\n"
        "* 100 Main St\n* 101 Main St\n* 102 Main St\n* 103 Main St\n* 104 Main St\n* 105 Main St"
    )
    validated = rv.validate_response(
        reply,
        [HumanMessage(content="List every sold home"), _msg(plain), AIMessage(content=reply)],
        strict=True,
        tool_results=[("query_database", plain)],
    )
    assert st.status_code(validated) == st.UNGROUNDED_ENTITY
    assert "105" not in validated
    assert st.status_message(validated) == st.LIMITATION_TEXT[st.UNGROUNDED_ENTITY]
    assert not any(ch.isdigit() for ch in st.status_message(validated))
    assert st.outcome(st.UNGROUNDED_ENTITY)["category"] == "grounding"
    assert not st.is_retryable(validated)


def test_address_spellings_and_user_named_addresses_are_allowed():
    res = _evidence_result([{"address": "100 North Main Street", "city": "Pittsburgh"}])
    reply = "The house at 100 N Main St is in Pittsburgh."
    validated = rv.validate_response(
        reply,
        [
            HumanMessage(
                content="Where is the house?",
            ),
            _msg(str(res)),
            AIMessage(content=reply),
        ],
        strict=True,
        tool_results=[("query_database", res)],
    )
    assert validated == reply

    plain = "[GENERATED SQL]\nSELECT address FROM sold_homes\n[RESULT]\naddress\n100 Main St\n101 Main St"
    user = HumanMessage(content="Is 999 Oak Ave in the data?")
    answer = "999 Oak Ave is not in the loaded rows."
    assert rv.validate_response(answer, [user, _msg(plain)], tool_results=[("query_database", plain)]) == answer


def test_a_question_about_an_unseen_address_is_not_rewritten():
    plain = "[GENERATED SQL]\nSELECT address FROM sold_homes\n[RESULT]\naddress\n100 Main St\n101 Main St"
    reply = "Do you mean 105 Main St?"
    assert rv.validate_response(reply, [_msg(plain)], tool_results=[("query_database", plain)]) == reply


def test_truncated_rows_do_not_trigger_the_address_gate():
    res = _evidence_result([{"address": "100 Main St"}], truncated=True)
    reply = "The rows include 100 Main St and 105 Main St."
    assert rv.validate_response(reply, [_msg(str(res))], strict=True, tool_results=[("query_database", res)]) == reply


def test_query_database_populates_tool_result_evidence_end_to_end(tmp_path_factory, monkeypatch):
    from agents import tools

    fx = census_fixture.activate(tmp_path_factory.mktemp("ev_fx"))
    try:
        monkeypatch.setattr(tools, "generate_sql", lambda *a, **k: "")
        out = tools.query_database.invoke({"request": "How many houses are in Pittsburgh?"})
        assert isinstance(out, tool_result.ToolResult)
        facts = out.facts()
        assert facts["ok"] is True and facts["row_count"] == 1
        assert facts["evidence"]["tables_queried"] == ["houses"]
        assert facts["evidence"]["rows"]
        # Second call hits semantic cache and still preserves ToolResult.evidence
        cached_out = tools.query_database.invoke({"request": "How many houses are in Pittsburgh?"})
        assert isinstance(cached_out, tool_result.ToolResult)
        assert cached_out.facts()["evidence"]["rows"] == facts["evidence"]["rows"]
    finally:
        census_fixture.deactivate(fx)
