"""בדיקות לכלים ולמחולל הנתונים. כל בדיקה רצה על עותק זמני, ולא נוגעת ב-data/."""

import csv
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pytest

from data import generate
from tools import it_tools as t


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch):
    generate.generate(tmp_path)
    monkeypatch.setattr(t, "DATA_DIR", tmp_path)
    return tmp_path


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


VALID = dict(employee_id="2041", category="network", priority="P1", team="Network", summary="VPN לא מתחבר")


# ---------- נתונים ----------

def test_generation_is_deterministic(data_dir, tmp_path_factory):
    other = tmp_path_factory.mktemp("second")
    generate.generate(other)
    for name in ("kb_articles.json", "employees.csv", "tickets.csv"):
        assert (data_dir / name).read_bytes() == (other / name).read_bytes()


def test_committed_reference_data_matches_generator(data_dir):
    # tickets.csv לא נבדק כאן, כי הרצת האפליקציה מוסיפה לו שורות
    for name in ("kb_articles.json", "employees.csv"):
        committed = (generate.DATA_DIR / name).read_bytes().replace(b"\r\n", b"\n")
        assert committed == (data_dir / name).read_bytes()


def test_articles_use_locked_values(data_dir):
    articles = json.loads((data_dir / "kb_articles.json").read_text(encoding="utf-8"))
    assert len(articles) == len({a["id"] for a in articles}) == 40
    assert {a["category"] for a in articles} == set(t.CATEGORIES)
    assert {a["escalation_team"] for a in articles} == set(t.TEAMS)


def test_planted_edge_cases(data_dir):
    employees, tickets = read(data_dir / "employees.csv"), read(data_dir / "tickets.csv")
    assert tuple(tickets[0]) == t.TICKET_FIELDS
    assert any(e["vpn_access"] == "false" for e in employees)
    assert any(e["warranty_until"] < "2026-12-17" for e in employees)
    assert any(row["status"] == "closed" for row in tickets)
    repeated = [k for k, n in Counter(
        (r["employee_id"], r["kb_id"]) for r in tickets if r["status"] == "open").items() if n > 1]
    assert [employee for employee, _ in repeated] == [generate.DUPLICATE_EMPLOYEE]


# ---------- search_kb ----------

@pytest.mark.parametrize("query, title", [
    ("המדפסת בקומה 3 לא מדפיסה", "המדפסת לא מדפיסה"),
    ("צריך התקנה של Power BI", "התקנת Power BI"),
    ("ה-VPN לא מתחבר מהבוקר", "VPN לא מתחבר"),
    ("קיבלתי מייל מוזר שמבקש ממני להזין סיסמה", "מייל חשוד או פישינג"),
    ("שכחתי את הסיסמה שלי", "איפוס סיסמה"),
    ("הלפטופ שלי נגנב מהרכב", "מחשב או טלפון ארגוני אבד או נגנב"),
    ("לא שומעים אותי בפגישות טימס", "אין קול או מיקרופון ב-Teams"),
    ("אקסל נתקע לי כל הזמן", "Excel נתקע או נסגר"),
    ("כל הקבצים שלי מוצפנים ויש דרישת תשלום", "חשד לתוכנת כופר"),
    ("הוואי פיי לא עובד", "אין חיבור ל-Wi-Fi במשרד"),
    ("אין לי הרשאה לתיקייה של המחלקה", "בקשת הרשאה לתיקייה משותפת"),
])
def test_search_finds_the_right_article(query, title):
    results = t.search_kb(query)
    assert title in [r["title"] for r in results]
    assert results == sorted(results, key=lambda r: -r["score"])


def test_search_limits_results_and_accepts_numeric_string():
    assert len(t.search_kb("VPN", top_k="1")) == 1


def test_search_returns_nothing_for_unrelated_text():
    assert t.search_kb("qqqq zzzz") == []


def test_vague_request_does_not_match_new_employee_article():
    # "לא עובד" (תקלה) מול "עובד חדש" (אדם)
    assert t.search_kb("זה לא עובד") == []
    assert t.search_kb("צריך לפתוח משתמש לעובד חדש")[0]["title"] == "פתיחת משתמש לעובד חדש"


@pytest.mark.parametrize("args", [("",), ("   ",), (None,), ("VPN", 0), ("VPN", "הרבה")])
def test_search_rejects_bad_input(args):
    assert "error" in t.search_kb(*args)


# ---------- get_employee ----------

def test_get_employee_returns_typed_fields():
    employee = t.get_employee("2041")
    assert employee["department"] == "כספים"
    assert employee["vpn_access"] is True
    assert isinstance(employee["warranty_active"], bool)
    assert t.get_employee(2041) == employee


def test_warranty_active_matches_date(data_dir):
    for row in read(data_dir / "employees.csv"):
        assert t.get_employee(row["employee_id"])["warranty_active"] == (row["warranty_until"] >= "2026-12-17")


@pytest.mark.parametrize("employee_id", ["9999", "", None, "2041; DROP"])
def test_get_employee_unknown(employee_id):
    assert "error" in t.get_employee(employee_id)


# ---------- get_open_tickets ----------

def test_outage_is_detected():
    result = t.get_open_tickets(category="network")
    assert result["suspected_outages"] == [
        {"department": "כספים", "category": "network", "employees_affected": 6}]
    assert result["count"] == len(result["tickets"])


def test_outage_is_visible_when_filtering_by_employee():
    result = t.get_open_tickets(employee_id="2041", category="network")
    assert result["count"] == 0
    assert len(result["suspected_outages"]) == 1


def test_no_outage_in_other_categories():
    for category in ("hardware", "software", "access", "security"):
        assert t.get_open_tickets(category=category)["suspected_outages"] == []


def test_one_employee_reporting_many_times_is_not_an_outage():
    for _ in range(6):
        t.create_ticket("2010", "hardware", "P3", "Desktop Support", "מדפסת")
    assert t.get_open_tickets(category="hardware")["suspected_outages"] == []


def test_duplicate_and_closed_tickets():
    assert t.get_open_tickets(employee_id="2010")["count"] == 2
    assert all(r["status"] == "open" for r in t.get_open_tickets()["tickets"])


def test_open_tickets_rejects_bad_filters():
    assert "error" in t.get_open_tickets(category="vpn")
    assert "error" in t.get_open_tickets(employee_id="9999")


# ---------- create_ticket ----------

def test_create_ticket_is_saved_and_returned(data_dir):
    before = read(data_dir / "tickets.csv")
    result = t.create_ticket(**VALID, kb_id="KB-001")
    after = read(data_dir / "tickets.csv")
    assert result["status"] == "created"
    assert after == before + [result["ticket"]]
    assert result["ticket_id"] not in {r["ticket_id"] for r in before}
    assert t.get_open_tickets(employee_id="2041")["count"] == 1


def test_outage_remains_after_creating_a_ticket():
    t.create_ticket(**VALID)
    assert t.get_open_tickets(category="network")["suspected_outages"][0]["employees_affected"] == 7


def test_summary_with_special_characters_survives(data_dir):
    t.create_ticket(**{**VALID, "summary": 'שגיאה, "timeout"\nשורה שנייה'})
    assert read(data_dir / "tickets.csv")[-1]["summary"] == 'שגיאה, "timeout" שורה שנייה'


@pytest.mark.parametrize("change", [
    {"employee_id": "9999"}, {"employee_id": None}, {"category": "vpn"}, {"priority": "P0"},
    {"team": "Everyone"}, {"summary": "  "}, {"kb_id": "KB-999"},
])
def test_invalid_ticket_writes_nothing(data_dir, change):
    before = (data_dir / "tickets.csv").read_bytes()
    assert "error" in t.create_ticket(**{**VALID, **change})
    assert (data_dir / "tickets.csv").read_bytes() == before


def test_concurrent_tickets_get_unique_ids():
    with ThreadPoolExecutor(8) as pool:
        ids = list(pool.map(lambda _: t.create_ticket(**VALID)["ticket_id"], range(20)))
    assert len(set(ids)) == 20


# ---------- עותק עבודה ----------

@pytest.fixture
def source_and_runtime(data_dir, tmp_path_factory, monkeypatch):
    runtime = tmp_path_factory.mktemp("app") / ".runtime"
    monkeypatch.setattr(t, "SOURCE_DIR", data_dir)
    monkeypatch.setattr(t, "RUNTIME_DIR", runtime)
    return data_dir, runtime


def test_working_copy_leaves_the_source_untouched(source_and_runtime):
    source, runtime = source_and_runtime
    before = (source / "tickets.csv").read_bytes()
    t.use_working_copy()
    ticket_id = t.create_ticket(**VALID)["ticket_id"]
    t.use_working_copy()  # rerun של Streamlit
    assert (source / "tickets.csv").read_bytes() == before
    assert read(runtime / "tickets.csv")[-1]["ticket_id"] == ticket_id


def test_working_copy_survives_restart_and_can_be_reset(source_and_runtime, monkeypatch):
    source, runtime = source_and_runtime
    t.use_working_copy()
    t.create_ticket(**VALID)
    monkeypatch.setattr(t, "DATA_DIR", source)  # תהליך חדש
    t.use_working_copy()
    assert t.get_open_tickets(employee_id="2041")["count"] == 1
    t.use_working_copy(reset=True)
    assert (runtime / "tickets.csv").read_bytes() == (source / "tickets.csv").read_bytes()


# ---------- חוזה משותף ----------

def test_tools_never_raise(data_dir):
    assert "error" in t.create_ticket(employee_id="2041")  # ארגומנטים חסרים
    for path in data_dir.iterdir():
        path.unlink()
    for result in (t.search_kb("VPN"), t.get_employee("2041"), t.get_open_tickets(), t.create_ticket(**VALID)):
        assert "generate.py" in result["error"]


def test_all_results_are_json():
    for result in (t.search_kb("VPN"), t.get_employee("2041"), t.get_open_tickets(), t.create_ticket(**VALID)):
        json.dumps(result, ensure_ascii=False)
