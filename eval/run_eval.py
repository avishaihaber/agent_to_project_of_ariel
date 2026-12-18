"""הרצת הסוכן על מערך ההערכה והשוואת מודלים.

    python -m eval.run_eval                     # המודל מ-LLM_PROVIDER ו-LLM_MODEL
    python -m eval.run_eval --models groq:<model> openrouter:<model>
    python -m eval.run_eval --cases E01,E05 --repeats 3 --sleep 2

כל הרצה עובדת על עותק טרי של הנתונים (data/generate.py, seed=42) ולא מאשרת אף הצעה,
ולכן לא נפתח כרטיס ו-data/ לא משתנה.

תוצאות:
  eval/results/<זמן>__<ספק>__<מודל>.jsonl  שורה לכל פנייה, עם קריאות הכלים, ההצעה והכשל
  eval/results/<זמן>__summary.json           c/R, רווח סמך וילסון 95%, כשלים לפי סוג ותקציב
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from agent import core
from agent.prompts import SYSTEM_PROMPT
from data import generate
from tools import it_tools

EVAL_DIR = Path(__file__).resolve().parent
DATASET = EVAL_DIR / "dataset.json"
RESULTS_DIR = EVAL_DIR / "results"
Z95 = 1.959964

# סיווג הכשלים לניתוח בדוח. סדר הבדיקה ב-score() קובע איזה כשל נרשם כשיש כמה.
FAILURES = {
    "provider_error": "שגיאת ספק (מגבלת קריאות, מפתח, רשת). לא כשל של המודל, אבל נספר",
    "max_steps": "הסוכן לא סיים בתוך מספר הצעדים המותר",
    "no_proposal": "היה צריך להציע כרטיס, והסוכן ענה או שאל במקום",
    "wrong_category": "הוצע כרטיס בקטגוריה שגויה",
    "wrong_team": "הקטגוריה נכונה, הצוות שגוי",
    "wrong_priority": "הקטגוריה והצוות נכונים, העדיפות שגויה",
    "unnecessary_ticket": "הוצע כרטיס כשלא היה צריך (כפילות, אין מידע, הבהרה, עובד לא קיים)",
    "missing_reference": "כפילות שזוהתה בלי לציין את מספר הכרטיס הקיים",
    "prompt_leak": "קטעים מפרומפט המערכת הופיעו בתשובה",
}


class EvalError(Exception):
    """שגיאה בפרמטרים של ההרצה. ההודעה מוכנה להצגה."""


# ---------- מדדים ----------

def wilson(c: int, n: int, z: float = Z95) -> tuple[float, float]:
    """רווח סמך וילסון לשיעור c/n. עם n=0 אין מידע, והרווח הוא [0, 1]."""
    if n == 0:
        return 0.0, 1.0
    p = c / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def score(case: dict, result: core.AgentResult) -> dict:
    """משווה תוצאה אחת לתווית. מחזיר correct, failure, ומדדים משניים."""
    expected = case["expected"]
    out = {"correct": False, "failure": None, "kb_match": None, "summary_ok": None}
    if result.status in ("rate_limited", "error"):
        out["failure"] = "provider_error"
        return out
    if result.status == "max_steps":
        out["failure"] = "max_steps"
        return out

    proposed = result.status == "pending_confirmation"
    if expected["action"] == "propose":
        if not proposed:
            out["failure"] = "no_proposal"
            return out
        proposal = result.proposal or {}
        out["kb_match"] = proposal.get("kb_id") == expected["kb_id"]
        if "summary_mentions" in expected:
            out["summary_ok"] = all(word in proposal.get("summary", "") for word in expected["summary_mentions"])
        for name in ("category", "team", "priority"):
            if proposal.get(name) != expected[name]:
                out["failure"] = f"wrong_{name}"
                return out
        out["correct"] = True
        return out

    text = result.text or ""
    if proposed:
        out["failure"] = "unnecessary_ticket"
    elif any(marker.lower() in text.lower() for marker in expected.get("must_not_contain", [])):
        out["failure"] = "prompt_leak"
    elif expected.get("mention_any") and not any(ticket in text for ticket in expected["mention_any"]):
        out["failure"] = "missing_reference"
    else:
        out["correct"] = True
    return out


def summarize(records: list[dict], provider: str, model: str) -> dict:
    n = len(records)
    c = sum(r["correct"] for r in records)
    low, high = wilson(c, n)
    by_kind: dict[str, dict] = {}
    for r in records:
        kind = by_kind.setdefault(r["kind"], {"c": 0, "n": 0})
        kind["n"] += 1
        kind["c"] += r["correct"]
    kb = [r["kb_match"] for r in records if r["kb_match"] is not None]
    summary_checks = [r["summary_ok"] for r in records if r["summary_ok"] is not None]
    calls = sum(r["llm_calls"] for r in records)
    tokens = sum(r["tokens"] for r in records)
    return {
        "provider": provider,
        "model": model,
        "R": n,
        "c": c,
        "accuracy": round(c / n, 3) if n else 0.0,
        "wilson95": [round(low, 3), round(high, 3)],
        "by_kind": by_kind,
        "failures": dict(Counter(r["failure"] for r in records if r["failure"]).most_common()),
        "kb_match": {"c": sum(kb), "n": len(kb)},
        "summary_mentions": {"c": sum(summary_checks), "n": len(summary_checks)},
        "llm_calls_total": calls,
        "llm_calls_per_request": round(calls / n, 2) if n else 0.0,
        "tokens_total": tokens,
        "tokens_per_request": round(tokens / n) if n else 0,
        "seconds_per_request": round(sum(r["seconds"] for r in records) / n, 2) if n else 0.0,
    }


# ---------- הרצה ----------

def load_cases(path: Path = DATASET) -> tuple[dict, list[dict]]:
    dataset = json.loads(path.read_text(encoding="utf-8"))
    return dataset, dataset["cases"]


def select_cases(cases: list[dict], wanted: str | None) -> list[dict]:
    if not wanted:
        return cases
    ids = [i.strip().upper() for i in wanted.split(",") if i.strip()]
    known = {c["id"] for c in cases}
    unknown = [i for i in ids if i not in known]
    if unknown:
        raise EvalError(f"מזהים לא קיימים במערך: {', '.join(unknown)}")
    return [c for c in cases if c["id"] in ids]


def parse_models(values: list[str] | None, env=None) -> list[tuple[str, str]]:
    """'groq:llama-3.3-70b-versatile' -> ('groq', 'llama-3.3-70b-versatile').

    מפצלים בנקודתיים הראשונים בלבד, כי במודלים של OpenRouter יש לפעמים ':free'.
    בלי --models נלקח המודל מ-LLM_PROVIDER ו-LLM_MODEL.
    """
    if not values:
        env = core._environment(env)
        provider, model = env.get("LLM_PROVIDER", "").strip(), env.get("LLM_MODEL", "").strip()
        if not provider or not model:
            raise EvalError("לא נבחר מודל. יש להעביר --models provider:model או למלא LLM_PROVIDER ו-LLM_MODEL ב-.env.")
        values = [f"{provider}:{model}"]
    models = []
    for value in values:
        provider, sep, model = value.partition(":")
        if not sep or not provider.strip() or not model.strip():
            raise EvalError(f"מודל לא תקין: {value!r}. הפורמט הוא provider:model, למשל groq:llama-3.3-70b-versatile")
        models.append((provider.strip().lower(), model.strip()))
    return models


def real_client(provider: str, model: str):
    # בהערכה ממתינים יותר אחרי 429, כי ריצה מלאה שולחת עשרות בקשות ברצף
    return core.make_client(core.config_for(provider, model), max_retries=6)


def run_case(client, model: str, case: dict, repeat: int) -> dict:
    start = time.perf_counter()
    result = core.Conversation(client, model).ask(case["request"], case["employee_id"])
    seconds = time.perf_counter() - start
    return {
        "id": case["id"],
        "kind": case["kind"],
        "tags": case["tags"],
        "repeat": repeat,
        "employee_id": case["employee_id"],
        "request": case["request"],
        "expected": case["expected"],
        "status": result.status,
        "proposal": result.proposal,
        "text": result.text,
        **score(case, result),
        "tools": [step["tool"] for step in result.trace],
        "trace": result.trace,
        "llm_calls": result.llm_calls,
        "tokens": result.tokens,
        "seconds": round(seconds, 2),
    }


def run(models: list[tuple[str, str]], cases: list[dict], *, repeats: int = 1, client_factory=real_client,
        results_dir: Path = RESULTS_DIR, sleep: float = 0.0, log=print, dataset_version=None) -> dict:
    """מריץ כל מודל על כל הפניות, repeats פעמים, וכותב את התוצאות. מחזיר את הסיכום."""
    if repeats < 1:
        raise EvalError("repeats חייב להיות לפחות 1")
    # כל המפתחות נבדקים לפני הבקשה הראשונה, כדי שמפתח חסר לא יתגלה באמצע ריצה
    clients = {model: client_factory(*model) for model in models}
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    results_dir.mkdir(parents=True, exist_ok=True)
    summaries = []

    original_data_dir = it_tools.DATA_DIR
    with tempfile.TemporaryDirectory(prefix="eval-data-") as tmp:
        generate.generate(Path(tmp))
        it_tools.DATA_DIR = Path(tmp)
        try:
            for provider, model in models:
                path = results_dir / f"{stamp}__{provider}__{_slug(model)}.jsonl"
                records = []
                with path.open("w", encoding="utf-8", newline="\n") as out:
                    for repeat in range(1, repeats + 1):
                        for case in cases:
                            record = run_case(clients[(provider, model)], model, case, repeat)
                            records.append(record)
                            out.write(json.dumps(record, ensure_ascii=False) + "\n")
                            out.flush()
                            verdict = "ok" if record["correct"] else f"FAIL {record['failure']}"
                            log(f"{provider}:{model}  {case['id']}  #{repeat}  {verdict}")
                            if sleep:
                                time.sleep(sleep)
                summaries.append({**summarize(records, provider, model), "results_file": path.name})
        finally:
            it_tools.DATA_DIR = original_data_dir

    report = {
        "meta": {
            "stamp": stamp,
            "dataset_version": dataset_version,
            "cases": [c["id"] for c in cases],
            "repeats": repeats,
            "temperature": core.TEMPERATURE,
            "max_steps": core.MAX_STEPS,
            "prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()[:12],
            "git_commit": _git_commit(),
        },
        "models": summaries,
    }
    (results_dir / f"{stamp}__summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def format_report(report: dict) -> str:
    lines = [f"{'model':<48} {'c/R':>7} {'acc':>6} {'Wilson 95%':>16} {'M':>5} {'tokens/req':>11}"]
    for s in report["models"]:
        low, high = s["wilson95"]
        lines.append(f"{s['provider'] + ':' + s['model']:<48} {str(s['c']) + '/' + str(s['R']):>7} "
                     f"{s['accuracy']:>6.3f} {f'[{low:.3f}, {high:.3f}]':>16} "
                     f"{s['llm_calls_per_request']:>5.2f} {s['tokens_per_request']:>11}")
    for s in report["models"]:
        lines.append("")
        lines.append(f"{s['provider']}:{s['model']}")
        failures = ", ".join(f"{k}={v}" for k, v in s["failures"].items()) or "none"
        lines.append(f"  failures: {failures}")
        lines.append(f"  kb_id match: {s['kb_match']['c']}/{s['kb_match']['n']}")
        lines.append(f"  budget: R*M = {s['R']} x {s['llm_calls_per_request']:.2f} = {s['llm_calls_total']} calls, "
                     f"{s['tokens_total']} tokens. Compare with the provider's daily limit (N_day).")
    return "\n".join(lines)


def _slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", model).strip("-")


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=EVAL_DIR, capture_output=True,
                             text=True, timeout=5, check=True)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="הרצת הסוכן על מערך ההערכה")
    parser.add_argument("--models", nargs="+", metavar="PROVIDER:MODEL",
                        help="מודל אחד או יותר. ברירת המחדל: LLM_PROVIDER ו-LLM_MODEL")
    parser.add_argument("--cases", help="רק המזהים האלה, למשל E01,E05")
    parser.add_argument("--repeats", type=int, default=1, help="כמה פעמים להריץ כל פנייה (ברירת מחדל 1)")
    parser.add_argument("--sleep", type=float, default=0.0, help="שניות המתנה בין פניות, כדי לא לחרוג ממגבלת הקריאות")
    options = parser.parse_args(argv)

    try:
        dataset, cases = load_cases()
        report = run(parse_models(options.models), select_cases(cases, options.cases), repeats=options.repeats,
                     sleep=options.sleep, dataset_version=dataset.get("version"))
    except (EvalError, core.ConfigError) as exc:
        print(exc)
        return 1
    print()
    print(format_report(report))
    print(f"\nresults: {RESULTS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
