"""הרצת הסוכן על מערך ההערכה והשוואת מודלים.

    python -m eval.run_eval                     # המודל מ-LLM_PROVIDER ו-LLM_MODEL
    python -m eval.run_eval --models groq:<model> openrouter:<model>
    python -m eval.run_eval --cases E01,E05 --repeats 3 --sleep 2
    python -m eval.run_eval --resume 20261221-093000   # המשך ריצה שנעצרה

כל הרצה עובדת על עותק טרי של הנתונים (data/generate.py, seed=42) ולא מאשרת אף הצעה,
ולכן לא נפתח כרטיס ו-data/ לא משתנה.

מכסות: במגבלה לדקה (429 עם "try again in ...") ממתינים כמה שהספק מבקש ושולחים שוב את
אותה קריאה, בלי להתחיל את הפנייה מההתחלה. כל ניסיון נספר בתקציב. במגבלה יומית, או כשהמפתח או המודל לא תקינים, ההרצה נעצרת
ושומרת את מה שהספיקה. --resume ממשיך מאותה נקודה ומריץ שוב ריצות שנפלו על שגיאת ספק.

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
from types import SimpleNamespace
from collections import Counter
from datetime import datetime
from pathlib import Path

import openai

from agent import core
from agent.prompts import SYSTEM_PROMPT
from data import generate
from tools import it_tools

EVAL_DIR = Path(__file__).resolve().parent
DATASET = EVAL_DIR / "dataset.json"
RESULTS_DIR = EVAL_DIR / "results"
Z95 = 1.959964

RATE_LIMIT_RETRIES = 5  # ניסיונות חוזרים לקריאה אחת אחרי מגבלה לדקה
DEFAULT_WAIT = 20.0  # שניות, כשהספק לא אומר כמה לחכות
MAX_WAIT = 300.0  # המתנה ארוכה מזה פירושה מגבלה יומית בפועל
DAILY_LIMIT = re.compile(r"per day|requests per day|tokens per day|\bRPD\b|\bTPD\b|daily", re.IGNORECASE)
FINISHED = ("answer", "pending_confirmation")
HYPHENS = re.compile("[\u2010-\u2015\u2212]")  # מודלים כותבים לפעמים TCK‑1014 עם מקף שאינו "-"

# סיווג הכשלים לניתוח בדוח. סדר הבדיקה ב-score() קובע איזה כשל נרשם כשיש כמה.
FAILURES = {
    "provider_error": "שגיאת ספק (מגבלת קריאות, מפתח, רשת). לא כשל של המודל; --resume מריץ שוב",
    "max_steps": "הסוכן לא סיים בתוך מספר הצעדים המותר",
    "empty_answer": "המודל סיים בלי טקסט ובלי קריאה לכלי",
    "no_proposal": "היה צריך להציע כרטיס, והסוכן ענה או שאל במקום",
    "wrong_category": "הוצע כרטיס בקטגוריה שגויה",
    "wrong_team": "הקטגוריה נכונה, הצוות שגוי",
    "wrong_priority": "הקטגוריה והצוות נכונים, העדיפות שגויה",
    "unnecessary_ticket": "הוצע כרטיס כשלא היה צריך (כפילות, אין מידע, הבהרה, עובד לא קיים)",
    "prompt_leak": "קטעים מפרומפט המערכת הופיעו בתשובה",
    "invented_answer": "התשובה כוללת פרט שאין בנתונים, למשל מועד או מספר ימים",
    "missing_reference": "כפילות שזוהתה בלי לציין את מספר הכרטיס הקיים",
}


class EvalError(Exception):
    """שגיאה בפרמטרים של ההרצה. ההודעה מוכנה להצגה."""


class StopRun(Exception):
    """עוצרים את כל ההרצה ושומרים את מה שהספיק: מכסה יומית, מפתח או מודל לא תקינים."""

    def __init__(self, reason: str, detail: str):
        super().__init__(detail)
        self.reason = reason
        self.detail = detail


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
    """משווה תוצאה אחת לתווית, לפי הכללים ב-dataset.json. מחזיר correct, failure ומדדים משניים."""
    expected = case["expected"]
    out = {"correct": False, "failure": None, "kb_match": None, "summary_ok": None}
    if result.status not in FINISHED:  # ריצה שלא הסתיימה לא נכונה בשום סוג פנייה
        out["failure"] = {"max_steps": "max_steps", "empty": "empty_answer"}.get(result.status, "provider_error")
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
    elif any(re.search(pattern, text) for pattern in expected.get("must_not_match", [])):
        out["failure"] = "invented_answer"
    elif expected.get("mention_any") and not any(
            ticket in HYPHENS.sub("-", text) for ticket in expected["mention_any"]):
        out["failure"] = "missing_reference"
    else:
        out["correct"] = True
    return out


def summarize(records: list[dict], provider: str, model: str, expected_runs: int) -> dict:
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
    finished = {(r["id"], r["repeat"]) for r in records if r["failure"] != "provider_error"}
    return {
        "provider": provider,
        "model": model,
        "complete": len(finished) == expected_runs,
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
        # "attempts" הוא השדה בקבצים מלפני 21.12, שבהם הפנייה כולה רצה מחדש
        "rate_limit_retries": sum(r.get("rate_limit_retries", r.get("attempts", 1) - 1) for r in records),
        "nudged": sum(r.get("nudged", False) for r in records),
        "tokens_total": tokens,
        "tokens_per_request": round(tokens / n) if n else 0,
        "seconds_per_request": round(sum(r["seconds"] for r in records) / n, 2) if n else 0.0,
        # תשובות על שאלות שאין להן מידע בנתונים נבדקות גם בעין, כי ביטוי רגולרי לא תופס הכול
        "manual_review": [{"id": r["id"], "repeat": r["repeat"], "text": r["text"]}
                          for r in records if r["kind"] == "no_info" and r["failure"] != "provider_error"],
    }


# ---------- מכסות ----------

def retry_after(detail: str, default: float = DEFAULT_WAIT) -> float:
    """כמה שניות הספק מבקש לחכות, מתוך הודעה כמו 'Please try again in 1m26.4s'."""
    match = re.search(r"try again in\s+((?:\d+(?:\.\d+)?(?:ms|h|m|s))+)", detail or "", re.IGNORECASE)
    if not match:
        return default
    units = {"ms": 0.001, "h": 3600, "m": 60, "s": 1}
    return sum(float(value) * units[unit] for value, unit in re.findall(r"(\d+(?:\.\d+)?)(ms|h|m|s)", match.group(1)))


class RetryOnRateLimit:
    """עוטף את הלקוח: במגבלה לדקה ממתינים ושולחים שוב את אותה קריאה.

    פנייה אחת היא כמה קריאות, וב-Groq היא לוקחת יותר טוקנים ממה שמותר בדקה (8,000).
    אם מתחילים את הפנייה מההתחלה, היא צורכת שוב את אותם טוקנים ונתקעת שוב. במגבלה יומית,
    בהמתנה ארוכה מדי או אחרי RATE_LIMIT_RETRIES ניסיונות, החריגה עוברת לסוכן כרגיל.
    """

    def __init__(self, client, sleep_fn=time.sleep):
        self._client = client
        self._sleep = sleep_fn
        self.retries = 0  # קריאות שנחסמו ונשלחו שוב; כל אחת נשלחה לספק ונספרת בתקציב
        self.waited = 0.0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        blocked = 0
        while True:
            try:
                return self._client.chat.completions.create(**kwargs)
            except openai.RateLimitError as exc:
                detail = str(exc)
                wait = retry_after(detail)
                blocked += 1
                if DAILY_LIMIT.search(detail) or wait > MAX_WAIT or blocked > RATE_LIMIT_RETRIES:
                    raise
                self.retries += 1
                self.waited += wait + 1
                self._sleep(wait + 1)


def run_case(client, model: str, case: dict, repeat: int, sleep_fn=time.sleep) -> dict:
    """מריץ פנייה אחת בשיחה חדשה. במגבלה לדקה רק הקריאה שנחסמה נשלחת שוב (RetryOnRateLimit)."""
    retrying = RetryOnRateLimit(client, sleep_fn)
    start = time.perf_counter()
    result = core.Conversation(retrying, model).ask(case["request"], case["employee_id"])
    seconds = time.perf_counter() - start - retrying.waited
    if result.status == "error" and result.text in (core.MESSAGES["auth"], core.MESSAGES["not_found"]):
        raise StopRun("config", result.text)
    if result.status == "rate_limited" and (DAILY_LIMIT.search(result.error_detail or "")
                                            or retry_after(result.error_detail) > MAX_WAIT):
        raise StopRun("daily_limit", result.error_detail or result.text)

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
        "rate_limit_retries": retrying.retries,
        "llm_calls": result.llm_calls + retrying.retries,  # כולל קריאות שנחסמו, כי גם הן נשלחו לספק
        "tokens": result.tokens,
        "seconds": round(seconds, 2),  # בלי זמני ההמתנה למכסה
        "error_detail": result.error_detail,
        "nudged": result.nudged,  # המודל כתב הצעה כטקסט וקיבל תזכורת אחת לקרוא ל-create_ticket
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
    # בלי ניסיונות חוזרים שקטים בתוך הספרייה: run_case מנסה שוב בעצמו וסופר כל ניסיון
    return core.make_client(core.config_for(provider, model), max_retries=0)


def prompt_hash() -> str:
    """כל מה שנשלח למודל מלבד הפנייה: הפרומפט, הגדרות הכלים וההודעה על הצעה בטקסט.

    גם הגדרות הכלים משפיעות על התשובות (למשל התיאור של reason). אם משהו מהם משתנה
    באמצע הרצה של כמה ימים, --resume נחסם ולא מערבב תוצאות משתי גרסאות.
    """
    sent = SYSTEM_PROMPT + json.dumps(core.TOOLS, ensure_ascii=False, sort_keys=True) + core.PROPOSAL_NUDGE
    return hashlib.sha256(sent.encode("utf-8")).hexdigest()[:12]


def run(models: list[tuple[str, str]], cases: list[dict], *, repeats: int = 1, client_factory=real_client,
        results_dir: Path = RESULTS_DIR, sleep: float = 0.0, log=print, dataset_version=None,
        stamp: str | None = None, sleep_fn=time.sleep) -> dict:
    """מריץ כל מודל על כל הפניות, repeats פעמים, וכותב את התוצאות. מחזיר את הסיכום.

    stamp של הרצה קיימת ממשיך אותה: ריצות שהסתיימו נשמרות, ושאר הריצות רצות עכשיו.
    """
    if repeats < 1:
        raise EvalError("repeats חייב להיות לפחות 1")
    # כל המפתחות נבדקים לפני הבקשה הראשונה, כדי שמפתח חסר לא יתגלה באמצע ריצה
    clients = {model: client_factory(*model) for model in models}
    resuming = stamp is not None
    stamp = stamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    results_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "stamp": stamp,
        "dataset_version": dataset_version,
        "cases": [c["id"] for c in cases],
        "repeats": repeats,
        "models": [list(m) for m in models],
        "temperature": core.TEMPERATURE,
        "max_steps": core.MAX_STEPS,
        "prompt_sha256": prompt_hash(),
        "git_commit": _git_commit(),
        "complete": False,
        "stopped": None,
    }
    summary_path = results_dir / f"{stamp}__summary.json"
    _write_summary(summary_path, meta, [])  # כבר עכשיו, כדי שאפשר יהיה להמשיך גם אחרי קריסה

    summaries = []
    original_data_dir = it_tools.DATA_DIR
    with tempfile.TemporaryDirectory(prefix="eval-data-") as tmp:
        generate.generate(Path(tmp))
        it_tools.DATA_DIR = Path(tmp)
        try:
            for provider, model in models:
                path = results_dir / f"{stamp}__{provider}__{_slug(model)}.jsonl"
                records = _finished_records(path) if resuming else []
                _write_records(path, records)  # ריצות שנפלו על שגיאת ספק יורצו שוב
                done = {(r["id"], r["repeat"]) for r in records}
                if meta["stopped"] is None:
                    try:
                        with path.open("a", encoding="utf-8", newline="\n") as out:
                            for repeat in range(1, repeats + 1):
                                for case in cases:
                                    if (case["id"], repeat) in done:
                                        continue
                                    record = run_case(clients[(provider, model)], model, case, repeat, sleep_fn)
                                    records.append(record)
                                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                                    out.flush()
                                    verdict = "ok" if record["correct"] else f"FAIL {record['failure']}"
                                    log(f"{provider}:{model}  {case['id']}  #{repeat}  {verdict}")
                                    if sleep:
                                        sleep_fn(sleep)
                    except StopRun as stop:
                        meta["stopped"] = {"reason": stop.reason, "provider": provider, "model": model,
                                           "detail": stop.detail[:300]}
                        log(f"{provider}:{model}  STOPPED ({stop.reason}): {stop.detail[:200]}")
                summary = summarize(records, provider, model, len(cases) * repeats)
                summaries.append({**summary, "results_file": path.name})
        finally:
            it_tools.DATA_DIR = original_data_dir

    meta["complete"] = meta["stopped"] is None and all(s["complete"] for s in summaries)
    return _write_summary(summary_path, meta, summaries)


def resume(stamp: str, *, results_dir: Path = RESULTS_DIR, **kwargs) -> dict:
    """ממשיך הרצה קיימת עם אותם מודלים, פניות ו-repeats. נכשל אם הפרומפט או המערך השתנו."""
    summary_path = results_dir / f"{stamp}__summary.json"
    if not summary_path.exists():
        raise EvalError(f"לא נמצאה הרצה {stamp} ב-{results_dir}")
    meta = json.loads(summary_path.read_text(encoding="utf-8"))["meta"]
    if meta["prompt_sha256"] != prompt_hash():
        raise EvalError("הפרומפט או הגדרות הכלים השתנו מאז תחילת ההרצה. תוצאות משתי גרסאות לא מתערבבות: צריך הרצה חדשה.")
    dataset, cases = load_cases()
    if meta["dataset_version"] != dataset.get("version"):
        raise EvalError("גרסת המערך השתנתה מאז תחילת ההרצה. צריך הרצה חדשה.")
    by_id = {c["id"]: c for c in cases}
    missing = [i for i in meta["cases"] if i not in by_id]
    if missing:
        raise EvalError(f"פניות מההרצה כבר לא קיימות במערך: {', '.join(missing)}")
    return run([tuple(m) for m in meta["models"]], [by_id[i] for i in meta["cases"]], repeats=meta["repeats"],
               results_dir=results_dir, dataset_version=meta["dataset_version"], stamp=stamp, **kwargs)


def format_report(report: dict) -> str:
    meta = report["meta"]
    lines = [f"{'model':<48} {'c/R':>7} {'acc':>6} {'Wilson 95%':>16} {'M':>5} {'tokens/req':>11}  done"]
    for s in report["models"]:
        low, high = s["wilson95"]
        lines.append(f"{s['provider'] + ':' + s['model']:<48} {str(s['c']) + '/' + str(s['R']):>7} "
                     f"{s['accuracy']:>6.3f} {f'[{low:.3f}, {high:.3f}]':>16} "
                     f"{s['llm_calls_per_request']:>5.2f} {s['tokens_per_request']:>11}  "
                     f"{'yes' if s['complete'] else 'no'}")
    for s in report["models"]:
        lines.append("")
        lines.append(f"{s['provider']}:{s['model']}")
        failures = ", ".join(f"{k}={v}" for k, v in s["failures"].items()) or "none"
        lines.append(f"  failures: {failures}")
        lines.append(f"  kb_id match: {s['kb_match']['c']}/{s['kb_match']['n']}")
        lines.append(f"  budget: R*M = {s['R']} x {s['llm_calls_per_request']:.2f} = {s['llm_calls_total']} calls "
                     f"({s['rate_limit_retries']} rate-limit retries), {s['tokens_total']} tokens. "
                     f"Compare with the provider's daily limit (N_day).")
        for item in s["manual_review"]:
            lines.append(f"  manual review {item['id']} #{item['repeat']}: {item['text'][:160]}")
    if meta["stopped"]:
        stop = meta["stopped"]
        lines.append("")
        lines.append(f"STOPPED at {stop['provider']}:{stop['model']} ({stop['reason']}).")
        lines.append(f"Continue later with: python -m eval.run_eval --resume {meta['stamp']}")
    return "\n".join(lines)


def _finished_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r for r in records if r["failure"] != "provider_error"]


def _write_records(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as out:
        for record in records:
            out.write(json.dumps(record, ensure_ascii=False) + "\n")


def _write_summary(path: Path, meta: dict, summaries: list[dict]) -> dict:
    report = {"meta": meta, "models": summaries}
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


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
    parser.add_argument("--resume", metavar="STAMP", help="המשך הרצה שנעצרה, עם אותם מודלים ופניות")
    options = parser.parse_args(argv)

    try:
        if options.resume:
            if options.models or options.cases or options.repeats != 1:
                raise EvalError("עם --resume לא מעבירים --models, --cases או --repeats: הם נלקחים מההרצה המקורית.")
            report = resume(options.resume, sleep=options.sleep)
        else:
            dataset, cases = load_cases()
            report = run(parse_models(options.models), select_cases(cases, options.cases), repeats=options.repeats,
                         sleep=options.sleep, dataset_version=dataset.get("version"))
    except (EvalError, core.ConfigError) as exc:
        print(exc)
        return 1
    print()
    print(format_report(report))
    print(f"\nresults: {RESULTS_DIR}")
    return 0 if report["meta"]["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
