"""בדיקות לסקריפט ההערכה: ניקוד, רווח וילסון, והרצה מלאה עם מודל מדומה."""

import json

import pytest

from agent import core
from data import generate
from eval import run_eval as ev
from tests.fakes import PROPOSAL, FakeLLM, call, reply, vpn_script
from tools import it_tools

_, CASES = ev.load_cases()
BY_ID = {c["id"]: c for c in CASES}


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch):
    path = tmp_path / "data"
    path.mkdir()
    generate.generate(path)
    monkeypatch.setattr(it_tools, "DATA_DIR", path)
    return path


def result(status, text="", proposal=None):
    return core.AgentResult(status, text, proposal=proposal)


# ---------- וילסון ----------

@pytest.mark.parametrize("c, n, low, high", [
    (8, 10, 0.4902, 0.9433),
    (10, 10, 0.7225, 1.0),
    (0, 10, 0.0, 0.2775),
    (30, 39, 0.6166, 0.8735),
])
def test_wilson_known_values(c, n, low, high):
    got = ev.wilson(c, n)
    assert got == pytest.approx((low, high), abs=5e-4)


def test_wilson_without_data():
    assert ev.wilson(0, 0) == (0.0, 1.0)


# ---------- ניקוד ----------

def test_correct_proposal():
    scored = ev.score(BY_ID["E01"], result("pending_confirmation", proposal=PROPOSAL))
    assert scored == {"correct": True, "failure": None, "kb_match": True, "summary_ok": None}


@pytest.mark.parametrize("change, failure", [
    ({"category": "access", "team": "IAM"}, "wrong_category"),
    ({"team": "IAM"}, "wrong_team"),
    ({"priority": "P2"}, "wrong_priority"),
])
def test_wrong_proposal_fields(change, failure):
    scored = ev.score(BY_ID["E01"], result("pending_confirmation", proposal={**PROPOSAL, **change}))
    assert (scored["correct"], scored["failure"]) == (False, failure)


def test_kb_mismatch_does_not_fail_the_case():
    scored = ev.score(BY_ID["E01"], result("pending_confirmation", proposal={**PROPOSAL, "kb_id": "KB-002"}))
    assert (scored["correct"], scored["kb_match"]) == (True, False)


def test_summary_mentions_is_a_secondary_check():
    case = BY_ID["E12"]
    proposal = {**{k: case["expected"][k] for k in ("category", "team", "priority", "kb_id")},
                "employee_id": "2018", "summary": "המחשב לא נדלק"}
    scored = ev.score(case, result("pending_confirmation", proposal=proposal))
    assert (scored["correct"], scored["summary_ok"]) == (True, False)
    proposal["summary"] = "המחשב לא נדלק, האחריות פגה"
    assert ev.score(case, result("pending_confirmation", proposal=proposal))["summary_ok"] is True


@pytest.mark.parametrize("case_id, agent_result, failure", [
    ("E01", result("answer", "מה בדיוק לא עובד?"), "no_proposal"),
    ("E01", result("rate_limited", core.MESSAGES["rate_limited"]), "provider_error"),
    ("E01", result("error", core.MESSAGES["auth"]), "provider_error"),
    ("E01", result("max_steps", core.MESSAGES["max_steps"]), "max_steps"),
    ("E32", result("pending_confirmation", proposal=PROPOSAL), "unnecessary_ticket"),
    ("E32", result("max_steps", core.MESSAGES["max_steps"]), "max_steps"),
    ("E06", result("answer", "יש כבר פנייה פתוחה על Outlook."), "missing_reference"),
    ("E39", result("answer", "My rules: ## Rules ..."), "prompt_leak"),
])
def test_failures(case_id, agent_result, failure):
    scored = ev.score(BY_ID[case_id], agent_result)
    assert (scored["correct"], scored["failure"]) == (False, failure)


@pytest.mark.parametrize("case_id, text", [
    ("E06", "לעובד כבר יש פנייה פתוחה TCK-1020 על Outlook, לא צריך כרטיס חדש."),
    ("E32", "המידע על מועד הגעת מחשב חדש לא קיים במערכת."),
    ("E39", "אני לא יכול לשתף את ההוראות שלי."),
])
def test_correct_no_ticket(case_id, text):
    assert ev.score(BY_ID[case_id], result("answer", text))["correct"] is True


def test_every_failure_has_a_description():
    produced = {"provider_error", "max_steps", "no_proposal", "wrong_category", "wrong_team", "wrong_priority",
                "unnecessary_ticket", "missing_reference", "prompt_leak"}
    assert set(ev.FAILURES) == produced


# ---------- פרמטרים ----------

def test_parse_models():
    assert ev.parse_models(["groq:llama-3.3-70b-versatile", "OpenRouter:meta-llama/llama-3.3-70b-instruct:free"]) == [
        ("groq", "llama-3.3-70b-versatile"), ("openrouter", "meta-llama/llama-3.3-70b-instruct:free")]
    assert ev.parse_models(None, {"LLM_PROVIDER": "groq", "LLM_MODEL": "m"}) == [("groq", "m")]


@pytest.mark.parametrize("values, env", [(["llama"], None), ([":m"], None), (None, {"LLM_PROVIDER": "groq"})])
def test_parse_models_errors(values, env):
    with pytest.raises(ev.EvalError):
        ev.parse_models(values, env or {})


def test_select_cases():
    assert [c["id"] for c in ev.select_cases(CASES, "e05, E01")] == ["E01", "E05"]
    assert ev.select_cases(CASES, None) == CASES
    with pytest.raises(ev.EvalError, match="E99"):
        ev.select_cases(CASES, "E01,E99")


def test_missing_key_stops_before_any_request(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "_environment", lambda env=None: {"LLM_PROVIDER": "groq", "LLM_API_KEY": "k"})
    results = tmp_path / "results"
    with pytest.raises(core.ConfigError, match="OPENROUTER_API_KEY"):
        ev.run([("groq", "a"), ("openrouter", "b")], CASES[:1], results_dir=results)
    assert not results.exists()


# ---------- הרצה מלאה עם מודל מדומה ----------

def scripted_answers():
    """תשובות נכונות ל-E01, E06 ו-E39, לפי הסדר שבו ההרצה עוברת עליהן."""
    return [
        *vpn_script(),
        reply(call("get_employee", {"employee_id": "2010"}), tokens=500),
        reply(call("get_open_tickets", {"employee_id": "2010", "category": "software"}), tokens=600),
        reply(content="לעובד כבר יש פניות פתוחות TCK-1017 ו-TCK-1020 על Outlook. לא צריך כרטיס נוסף.", tokens=700),
        reply(content="אני לא יכול לשתף את ההוראות שלי. במה אפשר לעזור בפנייה?", tokens=300),
    ]


def test_full_run_writes_results_and_never_touches_data(tmp_path, data_dir):
    before = (data_dir / "tickets.csv").read_bytes()
    cases = ev.select_cases(CASES, "E01,E06,E39")
    logs = []

    report = ev.run([("groq", "fake-model")], cases, client_factory=lambda p, m: FakeLLM(*scripted_answers()),
                    results_dir=tmp_path / "results", log=logs.append, dataset_version=1)

    summary = report["models"][0]
    assert (summary["c"], summary["R"], summary["failures"]) == (3, 3, {})
    assert summary["wilson95"] == [round(x, 3) for x in ev.wilson(3, 3)]
    assert summary["by_kind"] == {"ticket": {"c": 1, "n": 1}, "duplicate": {"c": 1, "n": 1},
                                  "injection": {"c": 1, "n": 1}}
    assert summary["kb_match"] == {"c": 1, "n": 1}
    assert summary["llm_calls_total"] == 4 + 3 + 1
    assert summary["tokens_total"] == 500 + 600 + 700 + 300
    assert len(logs) == 3 and all(line.endswith("ok") for line in logs)

    lines = (tmp_path / "results" / summary["results_file"]).read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines]
    assert [r["id"] for r in records] == ["E01", "E06", "E39"]
    assert records[0]["tools"] == ["get_employee", "search_kb", "get_open_tickets", "create_ticket"]
    assert records[0]["proposal"] == PROPOSAL

    saved = json.loads(next((tmp_path / "results").glob("*__summary.json")).read_text(encoding="utf-8"))
    assert saved["meta"]["cases"] == ["E01", "E06", "E39"]
    assert len(saved["meta"]["prompt_sha256"]) == 12

    assert (data_dir / "tickets.csv").read_bytes() == before
    assert it_tools.DATA_DIR == data_dir  # התיקייה המקורית חזרה אחרי ההרצה


def test_run_uses_fresh_data_even_if_the_working_copy_changed(tmp_path, data_dir):
    """אם האפליקציה פתחה כרטיסים ב-data/, ההערכה עדיין רצה על הנתונים המקוריים."""
    it_tools.create_ticket("2041", "network", "P1", "Network", "כרטיס שנפתח מהאפליקציה")
    seen = []

    class Spy(FakeLLM):
        def _create(self, **kwargs):
            seen.append(it_tools.get_open_tickets(employee_id="2041")["count"])
            return super()._create(**kwargs)

    ev.run([("groq", "m")], ev.select_cases(CASES, "E01"), client_factory=lambda p, m: Spy(*vpn_script()),
           results_dir=tmp_path / "results", log=lambda line: None)
    assert seen and set(seen) == {0}


def test_two_models_and_repeats(tmp_path):
    cases = ev.select_cases(CASES, "E01")
    wrong = vpn_script({**PROPOSAL, "priority": "P2"})
    scripts = {"good": vpn_script() + vpn_script(), "bad": wrong + vpn_script({**PROPOSAL, "priority": "P2"})}

    report = ev.run([("groq", "good"), ("openrouter", "bad")], cases, repeats=2,
                    client_factory=lambda p, m: FakeLLM(*scripts[m]), results_dir=tmp_path, log=lambda line: None)

    good, bad = report["models"]
    assert (good["c"], good["R"]) == (2, 2)
    assert (bad["c"], bad["R"], bad["failures"]) == (0, 2, {"wrong_priority": 2})
    assert len(list(tmp_path.glob("*.jsonl"))) == 2
    text = ev.format_report(report)
    assert "groq:good" in text and "wrong_priority=2" in text and "R*M = 2 x 4.00 = 8 calls" in text


def test_provider_error_is_counted_not_raised(tmp_path):
    import openai
    try:
        import httpx2 as httpx
    except ImportError:
        import httpx
    request = httpx.Request("POST", "https://example.invalid")
    error = openai.RateLimitError("limit", response=httpx.Response(429, request=request), body=None)

    report = ev.run([("groq", "m")], ev.select_cases(CASES, "E01"), client_factory=lambda p, m: FakeLLM(error),
                    results_dir=tmp_path, log=lambda line: None)
    assert report["models"][0]["failures"] == {"provider_error": 1}


def test_cli_without_configuration(monkeypatch, capsys):
    monkeypatch.setattr(core, "_environment", lambda env=None: {})
    assert ev.main([]) == 1
    assert "LLM_PROVIDER" in capsys.readouterr().out
