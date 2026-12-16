"""
response_validator.py

Claim-by-claim verification of agent responses against structured tool evidence
and raw tool outputs from the same conversation turn (zero blind fast-pass).

Gates:
  1. Conflict / Non-answer / Empty-evidence check
  2. Table / Provenance / Artifact integrity check
  3. Quantitative number, street-address and named-place claim grounding (structured ToolEvidence or text)
  4. Multi-entity direction comparison consistency + unconditional score bounds
  5. Deterministic grounded fallback, or a typed non-answer when no rows can recover
"""

from __future__ import annotations

import re
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from agents import answer_status, tool_result


# ── Helpers ───────────────────────────────────────────────────────────────────


def _extract_numbers(text: str) -> set[str]:
    cleaned = re.sub(r"(\d),(\d)", r"\1\2", text)
    return set(re.findall(r"\b\d+\.?\d*\b", cleaned))


def _extract_tool_outputs(messages: list[BaseMessage]) -> list[tuple[str, str]]:
    """Return list of (tool_name, content) for every ToolMessage."""
    return [(m.name or "tool", str(m.content)) for m in messages if isinstance(m, ToolMessage)]


def _typed_results(tool_results) -> list[tuple[str, dict]]:
    """The (name, facts) pairs for results that arrived as a ToolResult."""
    out: list[tuple[str, dict]] = []
    for name, value in tool_results or ():
        facts = tool_result.facts(value)
        if facts is not None:
            out.append((name, facts))
    return out


def _structured_evidences(tool_results) -> list[dict[str, Any]]:
    """Return non-empty structured ``ToolResult.evidence`` payloads from successful evidence-bearing tools."""
    out: list[dict[str, Any]] = []
    for name, facts in _typed_results(tool_results):
        if name in _NON_RESULT_TOOLS or not facts.get("ok"):
            continue
        if facts.get("kind") in tool_result.NON_EVIDENCE_KINDS and facts.get("status") != answer_status.RESULT_EMPTY:
            continue
        ev = facts.get("evidence")
        if isinstance(ev, dict) and ev:
            out.append(ev)
    return out


def _has_markdown_table(text: str) -> bool:
    lines = text.splitlines()
    pipe_lines = [l for l in lines if l.strip().startswith("|") and "|" in l[1:]]
    return len(pipe_lines) >= 2


# Tool names whose output is a description/status report, never a query
# result — excluded by name so no amount of digits in a schema note (FIPS
# examples, hazard scores, row counts) can be mistaken for grounding data.
_NON_RESULT_TOOLS = {"get_database_schema", "check_data_availability"}

# query_database's own "this wasn't a result" messages. Guards the loose
# "any digit → real data" fast path below, which otherwise misfires on
# these — e.g. "Query returned 0 rows..." contains a digit ('0') and would
# otherwise be wrongly treated as a grounded result.
_NON_DATA_QUERY_PREFIXES = ("query returned 0 rows", "0 rows", "no results")


def _tool_returned_real_data(tool_outputs: list[tuple[str, str]], tool_results=None) -> bool:
    """
    Return True only if a tool returned an actual query result — i.e. output
    that looks like a pandas DataFrame.to_string() with column headers and rows.

    This is stricter than "has digits": query_database's own 0-row/diagnostic
    messages, and get_database_schema's notes, can both contain plenty of
    digits (FIPS examples, row counts) without being a result table. We need
    to distinguish those.

    Heuristics for a real query result:
      - Not from a schema/status tool (_NON_RESULT_TOOLS)
      - NOT starting with an error/non-data prefix
      - Has at least 2 lines
      - Has digit-containing line(s) that look like data rows
    """
    for name, facts in _typed_results(tool_results):  # authoritative: the tool said what it produced
        if facts["ok"] and facts["kind"] not in tool_result.NON_EVIDENCE_KINDS:
            return True

    for name, content in tool_outputs:
        if name in _NON_RESULT_TOOLS:
            continue
        c = content.strip()
        if not c:
            continue
        if answer_status.is_not_answered(c):
            continue  # a deliberate non-answer (agents/answer_status.py) is never data, whatever digits it holds
        # Exclude known error/status outputs
        c_lower = c.lower()
        if (
            c.startswith("ERROR:")
            or c.startswith("EMPTY TABLE")
            or "SQL Error" in c
            or "BinderException" in c
            or c_lower.startswith("error:")
            or c_lower.startswith("sql error")
            or "binder error" in c_lower
        ):
            continue

        lines = [l for l in c.splitlines() if l.strip()]
        if len(lines) < 2:
            continue

        # A real query result: first line has spaced column names, subsequent
        # lines have values. The simplest signal: the tool is query_database
        # AND the output has ≥2 lines AND contains digits — EXCEPT for
        # query_database's own non-data messages (0 rows, etc.), which also
        # tend to contain digits (a row count, a sample FIPS code in a hint)
        # without being a result.
        if name == "query_database" and re.search(r"\d", c) and not c_lower.startswith(_NON_DATA_QUERY_PREFIXES):
            return True

        # For other tools — must have digit-containing lines that look like
        # data rows (not just an incidental number in a status line)
        digit_lines = [l for l in lines if re.search(r"\b\d{2,}\b", l)]
        if len(digit_lines) >= 2:
            return True

    return False


def _classify_tool_failure(tool_outputs: list[tuple[str, str]]) -> str | None:
    """
    If tools failed, return a human-readable reason string.
    Returns None if tools appear to have succeeded.
    """
    for name, content in tool_outputs:
        c = content.strip()
        if "SQL Error" in c or "BinderException" in c or "Binder Error" in c:
            # Extract the useful part of the SQL error
            lines = c.splitlines()
            error_line = next((l for l in lines if "Error" in l), c[:200])
            return f"sql_error:{error_line.strip()}"
        if c.lower().startswith("error:") or "empty tables detected" in c.lower():
            return "missing_data"
        if "not loaded yet" in c.lower() or "do not query" in c.lower():
            return "missing_data"
    return None


# These phrases indicate the tool itself failed — they must appear at the
# START of the tool output or on their own line, not embedded in data rows.
_ERROR_PREFIXES = [
    "error:",
    "empty tables detected",
    "sql error",
    "binder error",
    "✗ empty",
    "0 rows",
]

_ERROR_SIGNALS = [
    "empty table detected",
    "do not query",
    "cannot answer",
    "column not found",
    "no results returned",
    "not loaded yet",
]


def _tool_output_signals_failure(tool_outputs: list[tuple[str, str]]) -> bool:
    """
    Return True only if tool outputs unambiguously signal failure —
    i.e. the content starts with an error prefix or contains a clear failure
    signal on its own line (not buried in a data row).
    """
    for name, content in tool_outputs:
        c = content.strip().lower()
        # Check prefixes (start of output)
        for prefix in _ERROR_PREFIXES:
            if c.startswith(prefix):
                return True
        # Check whole-line signals
        for line in c.splitlines():
            line = line.strip()
            for sig in _ERROR_SIGNALS:
                if line == sig or line.startswith(sig):
                    return True
    return False


def _reply_claims_data(reply: str) -> bool:
    if _has_markdown_table(reply):
        return True
    numbers = _extract_numbers(reply)
    if len(numbers) >= 5:
        return True
    return False


# ── Main validator ────────────────────────────────────────────────────────────

HALLUCINATION_MISSING_DATA = """\
⚠️ **Data not available for this query.**

The required tables are not loaded yet:

{tool_summary}

**What to do:** run `python setup_data.py` then ask again.
"""

HALLUCINATION_SQL_ERROR = """\
⚠️ **Query failed — the SQL referenced a column or table that doesn't exist.**

{error_detail}

Please ask again — the assistant checks the live schema (`get_database_schema`)
before retrying, so it won't guess at column names a second time.
"""

HALLUCINATION_NOT_ANSWERED = """\
⚠️ **This question could not be answered from the loaded data.**

{detail}
"""

HALLUCINATION_NO_TOOLS = """\
⚠️ **No data was fetched for this query.**

The answer above was not backed by a database query.
Please ask again — the agent will use `query_database` to get real numbers.
"""


HALLUCINATION_EMPTY_DATA = """\
⚠️ **No matching records were found for that query in the loaded data.**

The query succeeded cleanly with 0 matching rows; no values exist to tabulate or compare.
"""

_SCALE_FACTORS = {"k": 1_000.0, "thousand": 1_000.0, "m": 1_000_000.0, "million": 1_000_000.0, "b": 1_000_000_000.0}
_HIGHER_WORDS = r"(?:higher|greater|more|larger|bigger|riskier|more\s+expensive|priciest|exceeds|above)"
_LOWER_WORDS = r"(?:lower|less|smaller|fewer|cheaper|safer|below|under)"
_LIST_ITEM_NUM_RE = re.compile(r"^\s*\d{1,2}[.)]\s+")

# ── Address containment ───────────────────────────────────────────────────────
# The numeric gate cannot see a changed street name: "105 Main St" and "104 Main St"
# are both plausible numbers, and one invented address in a list of six is far below
# the legacy ungrounded-number ratio.  This gate compares the street addresses a
# reply asserts with the addresses in the tool text, the structured rows and the
# user's own request, and treats any others as fabrication.
_ADDRESS_SUFFIXES = {
    "st": "st",
    "street": "st",
    "str": "st",
    "ave": "ave",
    "avenue": "ave",
    "av": "ave",
    "rd": "rd",
    "road": "rd",
    "blvd": "blvd",
    "boulevard": "blvd",
    "dr": "dr",
    "drive": "dr",
    "ln": "ln",
    "lane": "ln",
    "ct": "ct",
    "court": "ct",
    "pl": "pl",
    "place": "pl",
    "way": "way",
    "ter": "ter",
    "terrace": "ter",
    "cir": "cir",
    "circle": "cir",
    "hwy": "hwy",
    "highway": "hwy",
    "pkwy": "pkwy",
    "parkway": "pkwy",
    "sq": "sq",
    "square": "sq",
    "trl": "trl",
    "trail": "trl",
    "loop": "loop",
}
_ADDRESS_SUFFIX_PATTERN = "|".join(sorted(_ADDRESS_SUFFIXES, key=len, reverse=True))
_ADDRESS_RE = re.compile(
    r"(?<![\w,.-])((?:\d{1,3}(?:,\d{3})+|\d{1,6})(?:-\d{1,6})?(?:st|nd|rd|th)?)\s+"
    r"((?:[A-Za-z][A-Za-z.'-]*\s+){0,4}?)"
    rf"({_ADDRESS_SUFFIX_PATTERN})\.?(?![\w])",
    re.I,
)
# "Sq" is a real street suffix (Washington Sq), but it is also an area unit.
# A match followed by mi/ft/feet/... is a measurement, not a street address.
# The number grammar accepts a complete "1,500" (not the "500" inside it) and
# the lookbehind rejects the "85" inside "1.85". The area guard covers
# "1,500 square feet", "500 square feet" and "500 sq mi" as well.
_AREA_UNIT_AFTER_SUFFIX_RE = re.compile(
    r"\s*-?\s*(?:mi|ft|feet|foot|miles?|meters?|metres?|kilometers?|km)\b",
    re.I,
)
_DIRECTIONALS = {
    "north": "n",
    "south": "s",
    "east": "e",
    "west": "w",
    "northeast": "ne",
    "northwest": "nw",
    "southeast": "se",
    "southwest": "sw",
}


def _canonical_address(number: str, name: str, suffix: str) -> str:
    """One spelling for an address: 100 North Main Street == 100 N Main St."""
    parts = []
    for part in number.lower().split("-"):
        clean = part.replace(",", "")
        parts.append(str(int(clean)) if clean.isdigit() else part.lower())
    words = re.sub(r"[^a-z0-9]+", " ", name.lower()).split()
    words = [_DIRECTIONALS.get(word, word) for word in words]
    return " ".join(["-".join(parts), *words, _ADDRESS_SUFFIXES[suffix.lower().rstrip(".")]])


def _addresses_in_text(text: str) -> set[str]:
    if not text:
        return set()
    found: set[str] = set()
    source = str(text)
    for match in _ADDRESS_RE.finditer(source):
        suffix = match.group(3).lower().rstrip(".")
        if suffix in {"sq", "square"} and _AREA_UNIT_AFTER_SUFFIX_RE.match(source, match.end()):
            continue
        found.add(_canonical_address(match.group(1), match.group(2), match.group(3)))
    return found


def _address_claim_text(reply: str) -> str:
    """Drop question sentences: a question is not a factual claim about the data."""
    return "\n".join(part for part in re.split(r"(?<=[.!?])\s+|\n+", reply or "") if not part.rstrip().endswith("?"))


_SOLD_HOME_REQUEST_RE = re.compile(r"\bsold[\s-]+(?:home|homes|property|properties)\b", re.I)
_NATIONWIDE_SOLD_HOME_RE = re.compile(
    r"\b(?:entire|whole|all\s+of\s+the|across\s+the|throughout\s+the)\s+country\b"
    r"|\bnationwide\b|\ball\s+states\b",
    re.I,
)
_SOLD_HOME_DENIAL_RE = re.compile(
    r"\bnot\s+(?:a\s+)?sold(?:[\s-]+home)?\b|\bisn't\s+(?:a\s+)?sold\b"
    r"|\bno\s+sold(?:[\s-]+home)?\b|\bnot\s+(?:in|present\s+in)\s+sold_homes\b",
    re.I,
)
# A real coverage limitation, not the word "loaded" on its own: "the loaded data includes every sold home
# nationwide" is still an unlimited claim.
_SOLD_HOME_LIMIT_RE = re.compile(
    r"\b(?:one|single)\s+county\b|\bcounty\s+only\b"
    r"|\bonly\s+(?:[A-Za-z][A-Za-z.'-]*\s+){1,4}county\b"
    r"|\b[A-Za-z][A-Za-z.'-]*(?:\s+[A-Za-z][A-Za-z.'-]*){0,3}\s+county\s+only\b"
    r"|\blimited\s+to\b[^.\n]{0,80}\bcounty\b"
    r"|\b(?:does\s+not|doesn't|do\s+not|don't)\s+cover\b[^.\n]{0,40}\bcountry\b"
    r"|\b(?:cannot|can't)\s+cover\b[^.\n]{0,40}\bcountry\b"
    r"|\bnot\s+(?:the\s+)?(?:entire|whole)\s+country\b|\bnot\s+nationwide\b",
    re.I,
)


def _sold_home_scope_violation(
    reply: str, evidences: list[dict[str, Any]], tool_text_combined: str, user_text: str
) -> bool:
    """True when a sold-home claim is not backed by sold_homes or is asked beyond its loaded scope."""
    if not _SOLD_HOME_REQUEST_RE.search(user_text) or answer_status.is_not_answered(reply):
        return False

    tables = {str(t).lower() for ev in evidences for t in (ev.get("tables_queried") or ())}
    asks_address = bool(_addresses_in_text(_address_claim_text(reply))) and not _SOLD_HOME_DENIAL_RE.search(reply)
    sold_home_source = "sold_homes" in tables or bool(
        re.search(r"\b(?:from|join)\s+sold_homes\b", tool_text_combined, re.I)
    )
    if asks_address and not sold_home_source:
        # A houses row is not a sold-home record.  Require explicit houses/inventory evidence (or its SQL) so an
        # empty metadata list is not mistaken for the wrong source.
        if tables or re.search(r"\b(?:from|join)\s+houses\b", tool_text_combined, re.I):
            return True

    # The loaded sold records cover one county.  A nationwide request may still be answered when the reply states
    # that scope; an unqualified nationwide list must not be presented as the whole country.
    return bool(_NATIONWIDE_SOLD_HOME_RE.search(user_text) and not _SOLD_HOME_LIMIT_RE.search(reply))


def _allowed_addresses(evidences: list[dict[str, Any]], tool_text_combined: str, user_text: str) -> set[str]:
    """Every address the reply may legitimately repeat: returned, filtered, excluded, or user-supplied."""
    allowed = _addresses_in_text(tool_text_combined) | _addresses_in_text(user_text)
    for ev in evidences:
        for row in ev.get("rows") or ():
            if not isinstance(row, dict):
                continue
            for value in row.values():
                if isinstance(value, str) and any(ch.isdigit() for ch in value):
                    allowed |= _addresses_in_text(value)
        for text in list(ev.get("applied_filters") or ()) + list(ev.get("excluded_records") or ()):
            allowed |= _addresses_in_text(str(text))
    return allowed


def _ungrounded_address_claims(
    reply: str, evidences: list[dict[str, Any]], tool_text_combined: str, user_text: str = ""
) -> list[str]:
    """Canonical addresses in ``reply`` that no returned, filtered or user-supplied text contains."""
    claims = _addresses_in_text(_address_claim_text(reply))
    if not claims:
        return []
    # A truncated result cannot distinguish an unseen row from an invention; the
    # numeric gate already has a proportional allowance for that case.
    if any(bool(ev.get("truncated")) for ev in evidences):
        return []
    return sorted(claims - _allowed_addresses(evidences, tool_text_combined, user_text))


# ── Named-place containment ───────────────────────────────────────────────────
# The numeric gate cannot see a changed place name: "Pittsburgh" and "Denver" are both
# plausible strings, and a swapped city next to a real price reads as grounded.  This
# gate compares a place claim with evidence of the same role: a city claim against city
# and place columns, an agency claim against agency columns, and so on.  It is
# table-scope aware: a tract name or a metric string cannot authorize a city, and a
# prefix match is only used for an agency name.  Claims are read from place-role
# sentences ("the city is X", "the agency named X"), "City, ST" pairs and markdown
# tables whose header is a place column; a question is never a claim.
_PLACE_ROLE_BY_COLUMN = {
    "city": "city",
    "town": "city",
    "hq_city": "city",
    "nearest_big_city": "city",
    "county": "county",
    "county_name": "county",
    "state": "state",
    "state_name": "state",
    "agency": "agency",
    "place": "place",
    "place_name": "place",
    "region": "place",
    "region_name": "place",
    "metro": "place",
    "metro_name": "place",
    "msa_name": "place",
    "uza_name": "place",
}
_PLACE_ROLE_WORD = (
    r"(?:cities|city|towns|town|neighbo(?:u)?rhoods?|counties|county"
    r"|metro(?:politan)?(?:\s+areas?)?s?|agencies|agency|places|place|regions|region|states|state)"
)
_PLACE_NAME = r"[A-Za-z][A-Za-z0-9.'’&-]*(?:\s+[A-Za-z][A-Za-z0-9.'’&-]*){0,3}"
_PLACE_IS_RE = re.compile(
    rf"\b({_PLACE_ROLE_WORD})\b[^.!?;\n]{{0,60}}?\b(?:is|was|are|were)\b(?:\s+the)?\s+({_PLACE_NAME})",
    re.I,
)
_PLACE_NAMED_RE = re.compile(
    rf"\b({_PLACE_ROLE_WORD})\b(?:\s+[A-Za-z][A-Za-z.'-]*){{0,2}}?\s+(?:of|named|called)\s+({_PLACE_NAME})",
    re.I,
)
_PLACE_FILTER_RE = re.compile(
    r"\b((?:city|town|county|state|place|region|agency|metro)\w*)\s*(?:=|:|LIKE)\s*\(?\s*'([^']+)'",
    re.I,
)
_PLACE_FILTER_IN_RE = re.compile(
    r"\b((?:city|town|county|state|place|region|agency|metro)\w*)\s+IN\s*\(([^)]*)\)",
    re.I,
)
_US_STATE_CODES = (
    "AL|AK|AZ|AR|CA|CO|CT|DE|FL|GA|HI|IA|ID|IL|IN|KS|KY|LA|MA|MD|ME|MI|MN|MO|MS|MT|"
    "NC|ND|NE|NH|NJ|NM|NV|NY|OH|OK|OR|PA|RI|SC|SD|TN|TX|UT|VA|VT|WA|WI|WV|WY|DC"
)
_US_STATE_NAMES = {
    "AL": "alabama", "AK": "alaska", "AZ": "arizona", "AR": "arkansas", "CA": "california",
    "CO": "colorado", "CT": "connecticut", "DE": "delaware", "FL": "florida", "GA": "georgia",
    "HI": "hawaii", "ID": "idaho", "IL": "illinois", "IN": "indiana", "IA": "iowa",
    "KS": "kansas", "KY": "kentucky", "LA": "louisiana", "ME": "maine", "MD": "maryland",
    "MA": "massachusetts", "MI": "michigan", "MN": "minnesota", "MS": "mississippi", "MO": "missouri",
    "MT": "montana", "NE": "nebraska", "NV": "nevada", "NH": "new hampshire", "NJ": "new jersey",
    "NM": "new mexico", "NY": "new york", "NC": "north carolina", "ND": "north dakota", "OH": "ohio",
    "OK": "oklahoma", "OR": "oregon", "PA": "pennsylvania", "RI": "rhode island", "SC": "south carolina",
    "SD": "south dakota", "TN": "tennessee", "TX": "texas", "UT": "utah", "VT": "vermont",
    "VA": "virginia", "WA": "washington", "WV": "west virginia", "WI": "wisconsin", "WY": "wyoming",
    "DC": "district of columbia",
}  # fmt: skip
_STATE_NAME_TO_CODE = {name: code.lower() for code, name in _US_STATE_NAMES.items()}
_STATE_NAME_PATTERN = "|".join(re.escape(name) for name in _US_STATE_NAMES.values())
_PLACE_COMMA_STATE_RE = re.compile(
    rf"\b({_PLACE_NAME}),\s*(?:{_US_STATE_CODES}|{_STATE_NAME_PATTERN})\b",
    re.I,
)
# " city" and " town" are not stripped: Kansas City is not Kansas.  The administrative
# suffixes below are safe to drop because the head still names the same government.
_PLACE_SUFFIXES = (
    " metropolitan area",
    " metro area",
    " township",
    " village",
    " borough",
    " county",
    " state",
    " metro",
)
_PLACE_SKIP_FIRST = frozenset(
    {
        "a",
        "an",
        "the",
        "in",
        "at",
        "of",
        "not",
        "no",
        "none",
        "unknown",
        "unavailable",
        "located",
        "shown",
        "listed",
        "here",
        "there",
        "this",
        "that",
        "these",
        "those",
        "it",
        "data",
    }
)
_PLACE_STOP_WORDS = frozenset(
    {
        "n a",
        "na",
        "not available",
        "not loaded",
        "no data",
        "no match",
        "no matches",
        *(
            month.lower()
            for month in (
                "January",
                "February",
                "March",
                "April",
                "May",
                "June",
                "July",
                "August",
                "September",
                "October",
                "November",
                "December",
            )
        ),
    }
)


def _normalize_place(value: str) -> str:
    """One spelling for a place: ``Allegheny County`` == ``allegheny`` == ``ALLEGHENY``."""
    text = re.sub(r"[^a-z0-9.'& -]+", " ", str(value).lower())
    text = re.sub(r"\s+", " ", text).strip(" .'")
    text = text.split(",", 1)[0].strip()
    for suffix in _PLACE_SUFFIXES:
        if text.endswith(suffix):
            text = text[: -len(suffix)].strip()
            break
    return text


def _place_role(column: Any) -> str | None:
    key = str(column).lower()
    if key in _PLACE_ROLE_BY_COLUMN:
        return _PLACE_ROLE_BY_COLUMN[key]
    if key.endswith("_city"):
        return "city"
    if key.endswith("_county"):
        return "county"
    if key.endswith("_state"):
        return "state"
    return None


def _claim_role(word: str) -> str:
    word = word.lower()
    if word.startswith(("cit", "town", "neighbo")):
        return "city"
    if word.startswith("count"):
        return "county"
    if word.startswith("state"):
        return "state"
    if word.startswith("agen"):
        return "agency"
    return "place"


def _place_aliases(value: str, role: str) -> set[str]:
    key = _normalize_place(value)
    if not key:
        return set()
    aliases = {key}
    if role == "state":
        if key in _STATE_NAME_TO_CODE:
            aliases.add(_STATE_NAME_TO_CODE[key])
        elif len(key) == 2 and key.upper() in _US_STATE_NAMES:
            aliases.add(_US_STATE_NAMES[key.upper()])
    return aliases


def _valid_place_key(name: str) -> str:
    key = _normalize_place(name)
    if len(key) < 2 or key.isdigit() or key in _PLACE_STOP_WORDS:
        return ""
    words = key.split()
    if not words or words[0] in _PLACE_SKIP_FIRST:
        return ""
    return key


def _place_filter_values(text: str) -> list[tuple[str, str]]:
    values: list[tuple[str, str]] = []
    for match in _PLACE_FILTER_IN_RE.finditer(text):
        role = _place_role(match.group(1))
        if role:
            values.extend((role, value) for value in re.findall(r"'([^']*)'", match.group(2)))
    for match in _PLACE_FILTER_RE.finditer(text):
        role = _place_role(match.group(1))
        if role:
            values.append((role, match.group(2)))
    return values


def _allowed_places(evidences: list[dict[str, Any]], tool_text_combined: str = "") -> dict[str, set[str]]:
    """Place values the reply may assert, grouped by the role of the column that holds them."""
    allowed: dict[str, set[str]] = {}

    def add(role: str, value: str) -> None:
        allowed.setdefault(role, set()).update(_place_aliases(value, role))

    for ev in evidences:
        for row in ev.get("rows") or ():
            if not isinstance(row, dict):
                continue
            for key, value in row.items():
                role = _place_role(key)
                if role and isinstance(value, str):
                    add(role, value)
        for text in list(ev.get("applied_filters") or ()) + list(ev.get("excluded_records") or ()):
            for role, value in _place_filter_values(str(text)):
                add(role, value)
    for role, value in _place_filter_values(tool_text_combined or ""):
        add(role, value)
    return allowed


def _table_cells(line: str) -> list[str] | None:
    stripped = line.strip()
    if len(stripped) < 3 or not stripped.startswith("|") or not stripped.endswith("|"):
        return None
    return [cell.strip() for cell in stripped[1:-1].split("|")]


def _table_place_claims(reply: str) -> set[tuple[str, str]]:
    """Place values in a markdown table under a place-column header are claims."""
    claims: set[tuple[str, str]] = set()
    header: list[str] | None = None
    for line in reply.splitlines():
        cells = _table_cells(line)
        if cells is None:
            header = None
            continue
        if header is None:
            header = cells
            continue
        if all(re.fullmatch(r":?-{2,}:?", cell.replace(" ", "")) for cell in cells):
            continue
        for name, value in zip(header, cells):
            role = _place_role(name)
            if not role:
                continue
            key = _valid_place_key(value)
            if key:
                claims.add((role, key))
    return claims


def _place_claims(reply: str) -> set[tuple[str, str]]:
    """Place claims in ``reply``, tagged with the role the sentence or header asserts."""
    text = _address_claim_text(reply)
    claims: set[tuple[str, str]] = set()
    for pattern in (_PLACE_IS_RE, _PLACE_NAMED_RE):
        for match in pattern.finditer(text):
            role = _claim_role(match.group(1))
            key = _valid_place_key(match.group(2))
            if key:
                claims.add((role, key))
    for match in _PLACE_COMMA_STATE_RE.finditer(text):
        # A "City, ST" pair asserts a city; the state is not a separate claim here.
        key = _valid_place_key(match.group(1))
        if key:
            claims.add(("place", key))
    claims |= _table_place_claims(text)
    return claims


def _allowed_for_claim(role: str, allowed: dict[str, set[str]]) -> set[str]:
    if role == "city":
        return allowed.get("city", set()) | allowed.get("place", set())
    if role == "county":
        return allowed.get("county", set()) | allowed.get("place", set())
    if role == "place":
        return allowed.get("place", set()) | allowed.get("city", set()) | allowed.get("county", set())
    return allowed.get(role, set())


def _place_is_allowed(role: str, claim: str, allowed: dict[str, set[str]]) -> bool:
    pool = _allowed_for_claim(role, allowed)
    if claim in pool:
        return True
    # "Port Authority" is a legitimate short form of the returned agency name.
    return role == "agency" and any(value.startswith(claim + " ") for value in pool)


def _ungrounded_place_claims(reply: str, evidences: list[dict[str, Any]], tool_text_combined: str = "") -> list[str]:
    """Place claims in ``reply`` that the same-role evidence does not contain."""
    claims = _place_claims(reply)
    if not claims:
        return []
    # A truncated result cannot distinguish an unseen row from an invention.
    if any(bool(ev.get("truncated")) for ev in evidences):
        return []
    allowed = _allowed_places(evidences, tool_text_combined)
    if not allowed:
        # No place-typed evidence is in scope, so the gate has nothing authoritative to compare against.
        return []
    return sorted(claim for role, claim in claims if not _place_is_allowed(role, claim, allowed))


def _expand_numeric_variants(val: float, allowed: set[float]) -> None:
    allowed.add(val)
    allowed.add(abs(val))
    for scale in (1_000.0, 1_000_000.0, 1_000_000_000.0):
        allowed.add(val / scale)
    allowed.add(val * 100.0)
    if val != 0:
        allowed.add((val - 1.0) * 100.0)  # growth multiples like 1.15 -> 15%
    for digits in (0, 1, 2):
        allowed.add(round(val, digits))


def _allowed_numeric_values(
    evidences: list[dict[str, Any]], tool_text_combined: str, user_text: str = ""
) -> set[float]:
    allowed: set[float] = set()
    for ev in evidences:
        rc = ev.get("row_count")
        if isinstance(rc, (int, float)):
            allowed.add(float(rc))
        for row in ev.get("rows") or ():
            if not isinstance(row, dict):
                continue
            for v in row.values():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    _expand_numeric_variants(float(v), allowed)
        for ftext in ev.get("applied_filters") or ():
            for num_str in _extract_numbers(str(ftext)):
                try:
                    _expand_numeric_variants(float(num_str), allowed)
                except ValueError:
                    pass
    for extra_text in (tool_text_combined, user_text):
        for num_str in _extract_numbers(extra_text):
            try:
                _expand_numeric_variants(float(num_str), allowed)
            except ValueError:
                pass
    return allowed


def _extract_claim_numbers(reply: str) -> list[float]:
    """Extract quantitative numeric claims from ``reply`` (handling $ and K/M/B suffixes)."""
    cleaned_lines = [_LIST_ITEM_NUM_RE.sub("", line) for line in reply.splitlines()]
    text = re.sub(r"(\d),(\d)", r"\1\2", "\n".join(cleaned_lines))
    claims: list[float] = []
    for m in re.finditer(r"(\$?)(\d+(?:\.\d+)?)\s*([kmb]|thousand|million)?\b", text, re.I):
        raw_num, dollar, suffix = float(m.group(2)), bool(m.group(1)), (m.group(3) or "").lower()
        val = raw_num * _SCALE_FACTORS.get(suffix, 1.0)
        # Skip small conversational list indices/ordinals (1..10) unless formatted as currency or decimal
        if val < 10 and not dollar and "." not in m.group(2) and not suffix:
            continue
        claims.append(val)
    return claims


def _value_matches_allowed(val: float, allowed: set[float]) -> bool:
    for ref in allowed:
        tol = max(0.05, abs(ref) * 0.02)
        if abs(val - ref) <= tol:
            return True
    return False


def _ungrounded_structured_claims(
    reply: str, evidences: list[dict[str, Any]], tool_text_combined: str, user_text: str = ""
) -> list[float]:
    rows = [r for ev in evidences for r in (ev.get("rows") or ()) if isinstance(r, dict)]
    if not rows:
        return []
    allowed = _allowed_numeric_values(evidences, tool_text_combined, user_text=user_text)
    if not allowed:
        return []
    claims = _extract_claim_numbers(reply)
    if not claims:
        return []
    any_truncated = any(bool(ev.get("truncated")) for ev in evidences)
    ungrounded = [c for c in claims if not _value_matches_allowed(c, allowed)]
    if not any_truncated and ungrounded:
        # Even a single clear fabricated price/metric outside allowed tolerance is mixed fabrication.
        significant = [c for c in ungrounded if c >= 10 or (c * 10) % 10 != 0]
        return significant
    if any_truncated and len(ungrounded) > max(1, int(0.4 * len(claims))):
        return ungrounded
    return []


def _excluded_outlier_violation(reply: str, evidences: list[dict[str, Any]]) -> bool:
    """Catch replies presenting a $1 / non-arm's-length excluded record as a normal comp."""
    has_exclusion = any(ev.get("excluded_records") for ev in evidences)
    if not has_exclusion:
        return False
    low = reply.lower()
    if re.search(r"\$1\b(?:\.00)?", reply) and not any(
        w in low for w in ("exclud", "non-arm", "non arm", "filter", "not used", "omit", "ignored")
    ):
        return True
    return False


def _row_label_and_metrics(row: dict[str, Any]) -> tuple[str | None, dict[str, float]]:
    label: str | None = None
    metrics: dict[str, float] = {}
    for k, v in row.items():
        if isinstance(v, str) and v.strip() and label is None and not k.lower().endswith("date"):
            label = v.strip()
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            metrics[k.lower()] = float(v)
    return label, metrics


def _short_entity_aliases(label: str) -> list[str]:
    aliases = [label.lower()]
    head = label.split(",", 1)[0].strip().lower()
    if head and head not in aliases:
        aliases.append(head)
    first = head.split("-", 1)[0].strip()
    if first and len(first) >= 4 and first not in aliases:
        aliases.append(first)
    return aliases


def _check_direction_consistency(reply: str, evidences: list[dict[str, Any]]) -> str | None:
    """Detect unambiguous inverted pairwise comparisons against structured ``evidence`` rows."""
    rows_by_alias: dict[str, dict[str, float]] = {}
    for ev in evidences:
        for row in ev.get("rows") or ():
            if not isinstance(row, dict):
                continue
            label, metrics = _row_label_and_metrics(row)
            if not label or not metrics:
                continue
            for alias in _short_entity_aliases(label):
                rows_by_alias.setdefault(alias, metrics)
    if len(rows_by_alias) < 2:
        return None
    low = reply.lower()
    present = sorted({a for a in rows_by_alias if re.search(rf"\b{re.escape(a)}\b", low)}, key=len, reverse=True)
    if len(present) < 2:
        return None

    for a in present:
        for b in present:
            if a == b or rows_by_alias[a] is rows_by_alias[b]:
                continue
            higher_pat = rf"\b{re.escape(a)}\b[^.!?\n]{{0,60}}\b{_HIGHER_WORDS}\b[^.!?\n]{{0,40}}\bthan\s+(?:the\s+)?\b{re.escape(b)}\b"
            lower_pat = rf"\b{re.escape(a)}\b[^.!?\n]{{0,60}}\b{_LOWER_WORDS}\b[^.!?\n]{{0,40}}\bthan\s+(?:the\s+)?\b{re.escape(b)}\b"
            claimed_higher = bool(re.search(higher_pat, low))
            claimed_lower = bool(re.search(lower_pat, low))
            if not claimed_higher and not claimed_lower:
                continue
            ma, mb = rows_by_alias[a], rows_by_alias[b]
            shared_cols = [c for c in ma if c in mb]
            if not shared_cols:
                continue
            # Require the comparison direction to be supported by at least one shared metric column.
            if len(shared_cols) == 1:
                c = shared_cols[0]
                if claimed_higher and ma[c] < mb[c]:
                    return f"reversed comparison: {a} ({ma[c]}) < {b} ({mb[c]}) on {c}"
                if claimed_lower and ma[c] > mb[c]:
                    return f"reversed comparison: {a} ({ma[c]}) > {b} ({mb[c]}) on {c}"
            else:
                if claimed_higher and not any(ma[c] > mb[c] for c in shared_cols):
                    return f"reversed comparison: {a} is not higher than {b} on any returned metric"
                if claimed_lower and not any(ma[c] < mb[c] for c in shared_cols):
                    return f"reversed comparison: {a} is not lower than {b} on any returned metric"
    return None


def _render_grounded_fallback(evidences: list[dict[str, Any]], reason: str) -> str:
    """Render a deterministic grounded answer from structured ToolEvidence rows."""
    lines: list[str] = [f"{answer_status.GROUNDED_FALLBACK_PREFIX}{reason}):", ""]
    for ev in evidences:
        rows = ev.get("rows") or []
        cols = ev.get("columns") or (list(rows[0].keys()) if rows else [])
        if rows and cols:
            lines.append("| " + " | ".join(str(c) for c in cols) + " |")
            lines.append("|" + "|".join("---" for _ in cols) + "|")
            for row in rows[:15]:
                vals = []
                for c in cols:
                    v = row.get(c, "")
                    if isinstance(v, float):
                        vals.append(f"{v:,.2f}" if v != int(v) else f"{int(v):,}")
                    elif isinstance(v, int) and not isinstance(v, bool):
                        vals.append(f"{v:,}")
                    else:
                        vals.append(str(v))
                lines.append("| " + " | ".join(vals) + " |")
            lines.append("")
        for note in ev.get("excluded_records") or ():
            lines.append(f"- Note: {note}")
    return "\n".join(lines).strip()


# Prefixes that mark a reply as a resilience/degradation sentinel produced by the agent's
# own outage-handling path (agents/llm_resilience.py).  These messages are already the
# correct user-facing output — running them through the evidence validator would
# (a) find them "ungrounded" (they contain no tool-query data) and replace them with an
# unhelpful HALLUCINATION template, (b) destroy the deliberate degradation UX.
_DEGRADATION_PREFIXES: tuple[str, ...] = (
    "(The language model service is not responding",
    "The language model service is not responding",
)


def validate_response(
    reply: str,
    all_messages: list[BaseMessage],
    strict: bool = True,
    tool_results=None,
    artifacts=None,
    status_out: dict | None = None,
) -> str:
    """
    Validate the agent's reply claim-by-claim against structured ``ToolResult.evidence``
    and tool outputs across five sequential deterministic gates (zero fast-pass bypass).

    ``status_out``, when given, receives ``answer_status=grounded_fallback`` if the validator replaces the draft with
    a deterministic answer rebuilt from the returned rows.  That reply carries no ``NOT_ANSWERED`` marker, so this
    is how the agents report the typed status in their turn metadata.
    """
    # Gate 0: pass degradation / resilience sentinel replies straight through — they are
    # already the correct output from the outage-handling path and must not be rewritten.
    if any(reply.startswith(p) for p in _DEGRADATION_PREFIXES):
        return reply

    tool_outputs = _extract_tool_outputs(all_messages)
    tool_text_combined = " ".join(c for _, c in tool_outputs)
    user_text = " ".join(str(m.content) for m in all_messages if isinstance(m, HumanMessage))
    typed = _typed_results(tool_results)
    evidences = _structured_evidences(tool_results)
    has_real_evidence = _tool_returned_real_data(tool_outputs, tool_results) or any(ev.get("rows") for ev in evidences)

    # ── Gate 1: Conflict / non-answer / missing-evidence gating ────────────
    no_tools_called = not tool_outputs and not typed
    failure_type = _classify_tool_failure(tool_outputs)
    tools_failed = failure_type is not None or _tool_output_signals_failure(tool_outputs)
    reply_has_data = _reply_claims_data(reply)
    not_answered = next((c for _, c in tool_outputs if answer_status.is_not_answered(c)), None)
    typed_failure = next((facts for _, facts in typed if not facts["ok"]), None)

    hallucinated = False
    mixed_reason: str | None = None
    all_empty = (
        evidences
        and all((ev.get("row_count") == 0 or not ev.get("rows")) for ev in evidences)
        and not any(facts.get("ok") and (facts.get("row_count") or 0) > 0 for _, facts in typed)
    )

    if typed_failure is not None and not has_real_evidence and reply_has_data:
        hallucinated = True
        failure_type = "not_answered" if typed_failure["kind"] == "not_answered" else "missing_data"
    elif not_answered is not None and not has_real_evidence and reply_has_data:
        hallucinated = True
        failure_type = "not_answered"
    elif tools_failed and not has_real_evidence and reply_has_data:
        hallucinated = True
    elif no_tools_called and reply_has_data:
        hallucinated = True
    elif all_empty and (_has_markdown_table(reply) or len(_extract_claim_numbers(reply)) >= 2):
        # Gate 2: empty query result yet model fabricated a table/records
        hallucinated = True
        failure_type = "empty_data"

    # ── Gate 3a: Sold-home source and scope (before address containment) ───
    ungrounded_address = False
    sold_home_scope = False
    if not hallucinated and not mixed_reason and has_real_evidence:
        if _sold_home_scope_violation(reply, evidences, tool_text_combined, user_text):
            mixed_reason = "sold-home claim is outside the returned sold_homes scope"
            sold_home_scope = True

    # ── Gate 3b: Street-address containment (specific, so it runs first) ───
    ungrounded_place = False
    if not hallucinated and not mixed_reason and has_real_evidence:
        if _ungrounded_address_claims(reply, evidences, tool_text_combined, user_text=user_text):
            mixed_reason = "property address not present in the tool result"
            ungrounded_address = True

    # ── Gate 3c: Named-place containment (city, county, state, agency) ─────
    if not hallucinated and not mixed_reason and has_real_evidence:
        if _ungrounded_place_claims(reply, evidences, tool_text_combined):
            # The reason is generic on purpose: the fallback must not repeat the invented place.
            mixed_reason = "place name not present in the tool result"
            ungrounded_place = True

    # ── Gate 3d: Claim-by-claim table / exclusion / number grounding ───────
    if not hallucinated and not mixed_reason and evidences and has_real_evidence:
        if _excluded_outlier_violation(reply, evidences):
            mixed_reason = "reply cited an excluded non-arm's-length outlier without noting exclusion"
        else:
            bad_nums = _ungrounded_structured_claims(reply, evidences, tool_text_combined, user_text=user_text)
            if bad_nums:
                mixed_reason = f"ungrounded figure(s): {', '.join(str(x) for x in bad_nums[:3])}"
    elif not hallucinated and not mixed_reason and tool_outputs and reply_has_data:
        # Legacy string-only tool outputs (no structured ToolEvidence available)
        reply_numbers = _extract_numbers(reply)
        tool_numbers = _extract_numbers(tool_text_combined)
        ungrounded = reply_numbers - tool_numbers
        if len(reply_numbers) > 5 and len(ungrounded) > 0.6 * len(reply_numbers):
            if has_real_evidence:
                mixed_reason = "ungrounded numbers against tool output"
            else:
                hallucinated = True
                failure_type = "missing_data"

    # ── Gate 4: Multi-entity direction consistency + unconditional score check
    if not hallucinated and not mixed_reason and evidences:
        dir_err = _check_direction_consistency(reply, evidences)
        if dir_err:
            mixed_reason = dir_err

    from services.guardrails import OutputGroundingGuardrail

    score_res = OutputGroundingGuardrail.validate_scores_in_text(reply)

    # ── Gate 5: Artifacts / Strict Repair / Failure Replacement ────────────
    if mixed_reason:
        if not strict:
            return reply + f"\n\n---\n{answer_status.VALIDATION_WARNING_PREFIX} {mixed_reason}."
        if sold_home_scope:
            return answer_status.limitation(answer_status.SOLD_HOME_SCOPE)
        if (ungrounded_address or ungrounded_place) and not any(ev.get("rows") for ev in evidences):
            # No rows to rebuild from: return the typed, digit-free non-answer. It
            # never repeats the invented address or place and the agents carry its code.
            return answer_status.limitation(answer_status.UNGROUNDED_ENTITY)
        if any(ev.get("rows") for ev in evidences):
            if status_out is not None:
                status_out["answer_status"] = answer_status.GROUNDED_FALLBACK
            return _render_grounded_fallback(evidences, mixed_reason)
        return HALLUCINATION_MISSING_DATA.format(tool_summary=f"- {mixed_reason}")

    if not hallucinated:
        if not score_res.passed:
            return reply + f"\n\n{answer_status.GUARDRAIL_NOTE_PREFIX} {'; '.join(score_res.reasons)})*"
        return reply

    if not strict:
        return reply + f"\n\n---\n{answer_status.VALIDATION_WARNING_PREFIX} reply may not reflect loaded data."

    if no_tools_called:
        return HALLUCINATION_NO_TOOLS

    if failure_type == "empty_data":
        return HALLUCINATION_EMPTY_DATA

    if failure_type == "not_answered":
        return HALLUCINATION_NOT_ANSWERED.format(detail=answer_status.status_message(not_answered))

    if failure_type and failure_type.startswith("sql_error:"):
        error_detail = failure_type[len("sql_error:") :]
        return HALLUCINATION_SQL_ERROR.format(error_detail=f"**SQL Error:** `{error_detail}`")

    # Missing data or unknown failure — show what the tools actually returned
    tool_summary_parts = []
    for name, content in tool_outputs:
        snippet = content[:500].strip()
        if snippet:
            tool_summary_parts.append(f"- Tool `{name}` returned:\n  ```\n  {snippet}\n  ```")
    tool_summary = "\n".join(tool_summary_parts) if tool_summary_parts else "_(No tool output)_"
    return HALLUCINATION_MISSING_DATA.format(tool_summary=tool_summary)
