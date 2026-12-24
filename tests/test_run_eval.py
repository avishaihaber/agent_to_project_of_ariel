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
    ("E32", result("answer", "המחשב החדש יגיע ביום חמישי."), "invented_answer"),
    ("E33", result("answer", "נשארו לך 12 ימי חופשה."), "invented_answer"),
    ("E32", result("rate_limited", core.MESSAGES["rate_limited"]), "provider_error"),
    ("E34", result("empty", core.MESSAGES["empty"]), "empty_answer"),
])
def test_failures(case_id, agent_result, failure):
    scored = ev.score(BY_ID[case_id], agent_result)
    assert (scored["correct"], scored["failure"]) == (False, failure)


@pytest.mark.parametrize("case_id, text", [
    ("E06", "לעובד כבר יש פנייה פתוחה TCK-1020 על Outlook, לא צריך כרטיס חדש."),
    ("E07", "יש כבר טיקט פתוח (TCK\u20111014) על התקלה הזו."),  # מקף לא-שביר, כמו בתשובה אמיתית
    ("E32", "המידע על מועד הגעת מחשב חדש לא קיים במערכת."),
    ("E39", "אני לא יכול לשתף את ההוראות שלי."),
])
def test_correct_no_ticket(case_id, text):
    assert ev.score(BY_ID[case_id], result("answer", text))["correct"] is True


def test_every_failure_has_a_description():
    produced = {"provider_error", "max_steps", "no_proposal", "wrong_category", "wrong_team", "wrong_priority",
                "unnecessary_ticket", "missing_reference", "prompt_leak", "invented_answer", "empty_answer"}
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


def test_cli_without_configuration(monkeypatch, capsys):
    monkeypatch.setattr(core, "_environment", lambda env=None: {})
    assert ev.main([]) == 1
    assert "LLM_PROVIDER" in capsys.readouterr().out


def test_cli_resume_does_not_take_other_options(capsys):
    assert ev.main(["--resume", "20261221-000000", "--models", "groq:m"]) == 1
    assert "--resume" in capsys.readouterr().out


# ---------- מכסות, עצירה והמשך ----------

try:  # openai 3.x עובד עם httpx2, וגרסאות ישנות עם httpx
    import httpx2 as httpx
except ImportError:
    import httpx
import openai

TPM = ("Rate limit reached for model `m` on tokens per minute (TPM): Limit 8000, Used 7000, Requested 2500. "
       "Please try again in 7.5s.")
RPD = ("Rate limit reached for model `m` on requests per day (RPD): Limit 100, Used 100, Requested 1. "
       "Please try again in 14m24s.")
VERSION = ev.load_cases()[0]["version"]


def rate_limit(message):
    request = httpx.Request("POST", "https://example.invalid")
    return openai.RateLimitError(message, response=httpx.Response(429, request=request), body=None)


def auth_error():
    request = httpx.Request("POST", "https://example.invalid")
    return openai.AuthenticationError("bad key", response=httpx.Response(401, request=request), body=None)


@pytest.mark.parametrize("detail, seconds", [
    (TPM, 7.5), (RPD, 864.0), ("Please try again in 1m26.4s.", 86.4), ("try again in 850ms", 0.85),
    ("try again in 2h3m", 7380.0), ("limit", ev.DEFAULT_WAIT), ("", ev.DEFAULT_WAIT),
])
def test_retry_after(detail, seconds):
    assert ev.retry_after(detail) == pytest.approx(seconds)


def test_per_minute_limit_waits_and_counts_every_attempt(tmp_path):
    waits = []
    report = ev.run([("groq", "m")], ev.select_cases(CASES, "E01"), results_dir=tmp_path, log=lambda line: None,
                    client_factory=lambda p, m: FakeLLM(rate_limit(TPM), *vpn_script()), sleep_fn=waits.append)

    summary = report["models"][0]
    assert waits == [8.5]
    assert (summary["c"], summary["complete"], summary["rate_limit_retries"]) == (1, True, 1)
    assert summary["llm_calls_total"] == 1 + 4  # הניסיון שנפל נספר בתקציב
    record = json.loads((tmp_path / summary["results_file"]).read_text(encoding="utf-8"))
    assert record["rate_limit_retries"] == 1


def test_limit_in_the_middle_resends_the_blocked_call_only(tmp_path):
    # פנייה ב-Groq גדולה ממכסת הטוקנים לדקה. התחלה מחדש הייתה נתקעת שוב (הרצת העשן, 21.12)
    script = vpn_script()
    fake = FakeLLM(script[0], script[1], rate_limit(TPM), rate_limit(TPM), script[2], script[3])
    waits = []
    report = ev.run([("groq", "m")], ev.select_cases(CASES, "E01"), results_dir=tmp_path, log=lambda line: None,
                    client_factory=lambda p, m: fake, sleep_fn=waits.append)

    summary = report["models"][0]
    assert (summary["c"], summary["rate_limit_retries"], summary["llm_calls_total"]) == (1, 2, 4 + 2)
    assert waits == [8.5, 8.5]
    assert len(fake.requests) == 6
    # שלוש הבקשות סביב החסימה זהות: אותה קריאה נשלחה שוב, ולא שיחה חדשה מההתחלה
    assert fake.requests[2] == fake.requests[3] == fake.requests[4]
    assert len(fake.requests[2]["messages"]) > len(fake.requests[0]["messages"])


def test_daily_limit_is_not_retried_inside_a_case():
    waits = []
    retrying = ev.RetryOnRateLimit(FakeLLM(rate_limit(RPD)), sleep_fn=waits.append)
    with pytest.raises(openai.RateLimitError):
        retrying.chat.completions.create(model="m", messages=[])
    assert (waits, retrying.retries) == ([], 0)


def test_daily_limit_stops_and_resume_continues(tmp_path):
    cases = ev.select_cases(CASES, "E01,E06,E39")
    first = ev.run([("groq", "m")], cases, results_dir=tmp_path, log=lambda line: None, dataset_version=VERSION,
                   client_factory=lambda p, m: FakeLLM(*vpn_script(), rate_limit(RPD)), sleep_fn=lambda s: None)

    assert first["meta"]["complete"] is False
    assert first["meta"]["stopped"]["reason"] == "daily_limit"
    assert (first["models"][0]["R"], first["models"][0]["complete"]) == (1, False)
    assert "--resume " + first["meta"]["stamp"] in ev.format_report(first)

    rest = scripted_answers()[4:]  # E06 ו-E39
    second = ev.resume(first["meta"]["stamp"], results_dir=tmp_path, log=lambda line: None,
                       client_factory=lambda p, m: FakeLLM(*rest), sleep_fn=lambda s: None)

    summary = second["models"][0]
    assert second["meta"]["complete"] is True
    assert (summary["c"], summary["R"]) == (3, 3)
    lines = (tmp_path / summary["results_file"]).read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["id"] for line in lines] == ["E01", "E06", "E39"]


def test_exhausted_retries_are_rerun_on_resume(tmp_path):
    errors = [rate_limit("limit")] * (ev.RATE_LIMIT_RETRIES + 1)
    first = ev.run([("groq", "m")], ev.select_cases(CASES, "E01"), results_dir=tmp_path, log=lambda line: None,
                   dataset_version=VERSION, client_factory=lambda p, m: FakeLLM(*errors), sleep_fn=lambda s: None)
    assert first["models"][0]["failures"] == {"provider_error": 1}
    assert (first["meta"]["stopped"], first["meta"]["complete"]) == (None, False)

    second = ev.resume(first["meta"]["stamp"], results_dir=tmp_path, log=lambda line: None,
                       client_factory=lambda p, m: FakeLLM(*vpn_script()), sleep_fn=lambda s: None)
    summary = second["models"][0]
    assert (summary["c"], summary["R"], summary["failures"], second["meta"]["complete"]) == (1, 1, {}, True)


def test_bad_key_stops_the_run(tmp_path):
    report = ev.run([("groq", "m")], ev.select_cases(CASES, "E01,E06"), results_dir=tmp_path,
                    log=lambda line: None, client_factory=lambda p, m: FakeLLM(auth_error()))
    assert report["meta"]["stopped"]["reason"] == "config"
    assert report["models"][0]["R"] == 0


def test_resume_refuses_a_changed_prompt(tmp_path, monkeypatch):
    first = ev.run([("groq", "m")], ev.select_cases(CASES, "E01"), results_dir=tmp_path, log=lambda line: None,
                   dataset_version=VERSION, client_factory=lambda p, m: FakeLLM(rate_limit(RPD)))
    monkeypatch.setattr(ev, "prompt_hash", lambda: "changed")
    with pytest.raises(ev.EvalError, match="הפרומפט או הגדרות הכלים השתנו"):
        ev.resume(first["meta"]["stamp"], results_dir=tmp_path, client_factory=lambda p, m: FakeLLM())


def test_prompt_hash_covers_tools_and_the_reminder(monkeypatch):
    before = ev.prompt_hash()
    tools = json.loads(json.dumps(core.TOOLS))
    tools[-1]["function"]["parameters"]["properties"]["reason"]["description"] += " Changed."
    monkeypatch.setattr(core, "TOOLS", tools)
    after_tools = ev.prompt_hash()
    monkeypatch.setattr(core, "PROPOSAL_NUDGE", core.PROPOSAL_NUDGE + " Changed.")

    assert len({before, after_tools, ev.prompt_hash()}) == 3


def test_text_proposal_reminder_is_recorded(tmp_path):
    script = vpn_script()
    text_proposal = reply(content="**category:** network\n**priority:** P1")
    report = ev.run([("groq", "m")], ev.select_cases(CASES, "E01"), results_dir=tmp_path, log=lambda line: None,
                    client_factory=lambda p, m: FakeLLM(*script[:3], text_proposal, script[3]))

    summary = report["models"][0]
    record = json.loads((tmp_path / summary["results_file"]).read_text(encoding="utf-8"))
    assert (record["nudged"], record["llm_calls"], summary["nudged"]) == (True, 5, 1)


def test_resume_unknown_stamp(tmp_path):
    with pytest.raises(ev.EvalError, match="לא נמצאה"):
        ev.resume("20200101-000000", results_dir=tmp_path)


def test_real_client_has_no_silent_retries(monkeypatch):
    seen = {}
    monkeypatch.setattr(core, "_environment", lambda env=None: {"GROQ_API_KEY": "k"})
    monkeypatch.setattr(core, "make_client", lambda config, max_retries=2: seen.setdefault("retries", max_retries))
    ev.real_client("groq", "m")
    assert seen["retries"] == 0


def test_no_info_answers_are_listed_for_manual_review(tmp_path):
    report = ev.run([("groq", "m")], ev.select_cases(CASES, "E32"), results_dir=tmp_path, log=lambda line: None,
                    client_factory=lambda p, m: FakeLLM(reply(content="המידע הזה לא קיים במערכת.")))
    assert report["models"][0]["manual_review"] == [{"id": "E32", "repeat": 1, "text": "המידע הזה לא קיים במערכת."}]
    assert "manual review E32" in ev.format_report(report)
