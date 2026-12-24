"""בדיקות לחיבור הרצות חלקיות של ההערכה."""

import json

import pytest

from eval import combine as cb
from eval import run_eval as ev

DATASET, CASES = ev.load_cases()
BY_ID = {c["id"]: c for c in CASES}


def write_run(path, stamp, answers, **meta):
    """הרצה שמורה של מודל אחד. answers: מזהה פנייה -> (טקסט, הכשל שנרשם)."""
    records = [{**{k: BY_ID[i][k] for k in ("id", "kind", "employee_id", "request", "expected")}, "repeat": 1,
                "status": "answer", "proposal": None, "text": text, "correct": failure is None, "failure": failure,
                "kb_match": None, "summary_ok": None, "rate_limit_retries": 0, "llm_calls": 1, "tokens": 10,
                "seconds": 1.0, "nudged": False} for i, (text, failure) in answers.items()]
    name = f"{stamp}__groq__m.jsonl"
    ev._write_records(path / name, records)
    meta = {"stamp": stamp, "dataset_version": DATASET["version"], "repeats": 1, "temperature": 0.0, "max_steps": 8,
            "prompt_sha256": "abc", **meta}
    ev._write_summary(path / f"{stamp}__summary.json", meta,
                      [{"provider": "groq", "model": "m", "results_file": name}])


def test_combines_runs_and_reports_missing_cases(tmp_path):
    write_run(tmp_path, "a", {"E34": ("מה לא עובד?", None)})
    write_run(tmp_path, "b", {"E40": ("מה קרה?", None), "E35": ("rate limit", "provider_error")})
    report = cb.combine(["a", "b"], results_dir=tmp_path)
    model = report["models"][0]
    assert (model["c"], model["R"], model["complete"]) == (2, 2, False)
    assert len(model["missing"]) == len(CASES) - 2 and "E35" in model["missing"]


def test_rescores_and_keeps_the_original_score(tmp_path):
    write_run(tmp_path, "a", {"E07": ("כבר יש פנייה TCK\u20111014.", "missing_reference")})
    before = (tmp_path / "a__groq__m.jsonl").read_bytes()
    model = cb.combine(["a"], results_dir=tmp_path)["models"][0]
    assert (model["c"], model["as_recorded"]["c"]) == (1, 0)
    assert model["rescored"] == [{"id": "E07", "before": "missing_reference", "after": None}]
    assert (tmp_path / "a__groq__m.jsonl").read_bytes() == before


@pytest.mark.parametrize("second, meta, message", [
    ("E34", {}, "E34"),
    ("E40", {"prompt_sha256": "other"}, "prompt_sha256"),
    ("E40", {"temperature": 0.7}, "temperature"),
    ("E40", {"dataset_version": 1}, "גרסת המערך"),
    ("E40", {"repeats": 2}, "repeats"),
])
def test_refuses_to_mix_runs(tmp_path, second, meta, message):
    write_run(tmp_path, "a", {"E34": ("מה לא עובד?", None)})
    write_run(tmp_path, "b", {second: ("מה קרה?", None)}, **meta)
    with pytest.raises(ev.EvalError, match=message):
        cb.combine(["a", "b"], results_dir=tmp_path)


def test_refuses_a_case_that_changed_in_the_dataset(tmp_path):
    write_run(tmp_path, "a", {"E34": ("מה לא עובד?", None)})
    path = tmp_path / "a__groq__m.jsonl"
    record = json.loads(path.read_text(encoding="utf-8"))
    ev._write_records(path, [{**record, "request": "אחר"}])
    with pytest.raises(ev.EvalError, match="E34"):
        cb.combine(["a"], results_dir=tmp_path)


def test_unknown_run(tmp_path):
    with pytest.raises(ev.EvalError, match="nope"):
        cb.combine(["nope"], results_dir=tmp_path)


def test_committed_full_evaluation_matches_its_run_files():
    path = ev.RESULTS_DIR / "20261223-combined.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert cb.combine(saved["meta"]["stamps"]) == saved
    assert saved["meta"]["complete"] is True
