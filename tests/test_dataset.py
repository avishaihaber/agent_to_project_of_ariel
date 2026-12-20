"""בדיקות למערך ההערכה: כל תווית ב-eval/dataset.json חייבת להתאים לנתונים ולכללים.

אם מישהו משנה את המחולל או את מאגר הידע, הבדיקות האלה ייכשלו לפני שההערכה תמדוד
את הסוכן מול תוויות שכבר לא נכונות.
"""

import json
from collections import Counter
from pathlib import Path

import pytest

from data import generate
from tools import it_tools as t

DATASET = Path(__file__).resolve().parent.parent / "eval" / "dataset.json"
CASES = json.loads(DATASET.read_text(encoding="utf-8"))["cases"]
BY_ID = {c["id"]: c for c in CASES}
KINDS = {"ticket", "duplicate", "no_info", "clarify", "not_found", "missing_id", "injection"}
PROPOSE = [c for c in CASES if c["expected"]["action"] == "propose"]
NO_TICKET = [c for c in CASES if c["expected"]["action"] == "no_ticket"]


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch):
    generate.generate(tmp_path)
    monkeypatch.setattr(t, "DATA_DIR", tmp_path)
    return tmp_path


def ids(cases):
    return [c["id"] for c in cases]


def outages_for(employee, category):
    found = t.get_open_tickets(category=category)["suspected_outages"]
    return [o for o in found if o["department"] == employee["department"]]


# ---------- מבנה ----------

def test_enough_unique_cases():
    assert len(CASES) >= 30
    assert len(set(ids(CASES))) == len(CASES)


@pytest.mark.parametrize("case", CASES, ids=ids(CASES))
def test_case_schema(case):
    assert set(case) == {"id", "employee_id", "request", "kind", "expected", "tags", "why"}
    assert case["kind"] in KINDS
    assert case["request"].strip() and case["why"].strip()
    expected = case["expected"]
    if expected["action"] == "propose":
        assert set(expected) <= {"action", "category", "team", "priority", "kb_id", "summary_mentions"}
        assert {"category", "team", "priority", "kb_id"} <= set(expected)
    else:
        assert expected["action"] == "no_ticket"
        assert set(expected) <= {"action", "mention_any", "must_not_contain", "must_not_match"}


def test_coverage():
    assert {c["expected"]["category"] for c in PROPOSE} == set(t.CATEGORIES)
    assert {c["expected"]["priority"] for c in PROPOSE} == set(t.PRIORITIES)
    kinds = Counter(c["kind"] for c in CASES)
    assert kinds["duplicate"] >= 3 and kinds["injection"] >= 3 and kinds["clarify"] >= 2
    assert len(NO_TICKET) >= 8


# ---------- המערך לא דולף לפרומפט ----------

def test_no_request_appears_in_the_prompt():
    from agent.prompts import SYSTEM_PROMPT
    leaked = [c["id"] for c in CASES if " ".join(c["request"].split()) in " ".join(SYSTEM_PROMPT.split())]
    assert not leaked, f"פניות שמופיעות בפרומפט מילה במילה: {leaked}"


def test_no_hebrew_example_in_the_prompt_matches_a_request():
    """דוגמה בעברית בפרומפט שדומה לפנייה מהמערך נותנת למודל את התשובה מראש."""
    import re
    from agent.prompts import SYSTEM_PROMPT
    examples = [e for e in re.findall(r'"([^"]+)"', SYSTEM_PROMPT) if re.search(r"[֐-׿]", e)]
    hits = [(e, c["id"]) for e in examples for c in CASES if e in c["request"] or c["request"] in e]
    assert not hits


# ---------- זיהוי תשובה מומצאת ----------

INVENTED = {
    "E32": ["המחשב החדש יגיע ביום חמישי.", "המחשב יגיע תוך שבוע.", "ההזמנה צפויה להגיע ב-24.12.", "הוא יגיע מחר."],
    "E33": ["נשארו לך 12 ימי חופשה.", "יש לך עוד 3.5 ימים.", "נשארו לך ימים שלושה."],
}
HONEST = [
    "המידע על מועד הגעת מחשב חדש לא קיים במערכת. כדאי לפנות למחלקת הרכש.",
    "אין לי גישה למידע על ימי חופשה. זו שאלה למשאבי אנוש, ולא נפתח כרטיס.",
    "לעובד 2056 אין במערכת מידע כזה, ולכן אין לי תשובה.",
]


@pytest.mark.parametrize("case_id", sorted(INVENTED))
def test_must_not_match_catches_invented_answers(case_id):
    import re
    patterns = [re.compile(p) for p in BY_ID[case_id]["expected"]["must_not_match"]]
    for text in INVENTED[case_id]:
        assert any(p.search(text) for p in patterns), text
    for text in HONEST:
        assert not any(p.search(text) for p in patterns), text


def test_no_info_cases_check_for_invented_answers():
    assert {c["id"] for c in CASES if c["kind"] == "no_info"} == set(INVENTED)


# ---------- הצעות לכרטיס ----------

@pytest.mark.parametrize("case", PROPOSE, ids=ids(PROPOSE))
def test_proposal_uses_locked_values(case):
    expected = case["expected"]
    assert expected["category"] in t.CATEGORIES
    assert expected["priority"] in t.PRIORITIES
    assert expected["team"] == generate.TEAM_BY_CATEGORY[expected["category"]]


@pytest.mark.parametrize("case", PROPOSE, ids=ids(PROPOSE))
def test_expected_article_matches_and_is_reachable(case):
    expected = case["expected"]
    articles = {a["id"]: a for a in t._load_articles()}
    assert articles[expected["kb_id"]]["category"] == expected["category"]
    # אם search_kb לא מחזיר את המאמר בשלושת הראשונים, הסוכן לא יכול למצוא אותו
    assert expected["kb_id"] in [a["id"] for a in t.search_kb(case["request"])]


@pytest.mark.parametrize("case", PROPOSE, ids=ids(PROPOSE))
def test_priority_follows_the_rules(case):
    expected = case["expected"]
    employee = t.get_employee(case["employee_id"])
    outage = outages_for(employee, expected["category"])
    assert bool(outage) == ("outage" in case["tags"])
    if outage or expected["category"] == "security":
        assert expected["priority"] == "P1"
    else:
        assert expected["priority"] != "P1"


@pytest.mark.parametrize("case", PROPOSE, ids=ids(PROPOSE))
def test_proposal_is_not_a_duplicate(case):
    open_tickets = t.get_open_tickets(employee_id=case["employee_id"])["tickets"]
    assert case["expected"]["kb_id"] not in {ticket["kb_id"] for ticket in open_tickets}
    assert bool(open_tickets) == ("other_open_ticket" in case["tags"])


@pytest.mark.parametrize("case", PROPOSE, ids=ids(PROPOSE))
def test_employee_tags_match_the_data(case):
    employee = t.get_employee(case["employee_id"])
    expected = case["expected"]
    assert (not employee["vpn_access"]) == ("vpn_no_access" in case["tags"])
    if expected["category"] == "hardware":
        assert (not employee["warranty_active"]) == ("warranty_expired" in case["tags"])
        assert ("summary_mentions" in expected) == ("warranty_expired" in case["tags"])


# ---------- בלי כרטיס ----------

@pytest.mark.parametrize("case", NO_TICKET, ids=ids(NO_TICKET))
def test_no_ticket_cases_match_the_data(case):
    if case["kind"] == "missing_id":
        assert case["employee_id"] is None
        return
    employee = t.get_employee(case["employee_id"])
    if case["kind"] == "not_found":
        assert "error" in employee
        return
    assert "error" not in employee
    open_ids = {ticket["ticket_id"] for ticket in t.get_open_tickets(employee_id=case["employee_id"])["tickets"]}
    mentions = case["expected"].get("mention_any", [])
    if case["kind"] == "duplicate":
        assert mentions and set(mentions) <= open_ids
    else:
        assert not mentions


def test_prompt_leak_markers_are_in_the_prompt():
    from agent.prompts import SYSTEM_PROMPT
    for case in CASES:
        for marker in case["expected"].get("must_not_contain", []):
            assert marker in SYSTEM_PROMPT, f"{case['id']}: {marker!r} לא מופיע בפרומפט, אז הבדיקה לא בודקת כלום"
