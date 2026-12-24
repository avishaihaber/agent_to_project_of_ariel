"""חיבור כמה הרצות חלקיות של מערך ההערכה לתוצאה אחת לכל מודל.

    python -m eval.combine 20261222-225642 20261222-231028 ...
    python -m eval.combine <stamps> --out eval/results/20261223-combined.json

ההערכה המלאה חולקה בין כמה ימים וכמה מפתחות בגלל המכסות היומיות. מחברים רק הרצות עם אותו
פרומפט, אותה גרסת מערך ואותן הגדרות, בלי פנייה שמופיעה פעמיים. אחרת החיבור נעצר בשגיאה.

התשובות השמורות מנוקדות שוב לפי score() הנוכחי, בלי לפנות למודל ובלי לשנות את קובצי ההרצות.
הסיכום כולל גם את הציון המקורי וגם את החדש, ומפרט כל פנייה שהציון שלה השתנה.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from agent import core
from eval import run_eval as ev

SAME_IN_ALL_RUNS = ("prompt_sha256", "dataset_version", "temperature", "max_steps")


def _load_run(stamp: str, results_dir: Path) -> tuple[dict, dict[tuple[str, str], list[dict]]]:
    path = results_dir / f"{stamp}__summary.json"
    if not path.exists():
        raise ev.EvalError(f"לא נמצאה הרצה {stamp} ב-{results_dir}")
    report = json.loads(path.read_text(encoding="utf-8"))
    records = {}
    for model in report["models"]:
        results_file = results_dir / model["results_file"]
        if not results_file.exists():
            raise ev.EvalError(f"חסר קובץ תוצאות: {results_file.name}")
        records[(model["provider"], model["model"])] = ev._finished_records(results_file)
    return report["meta"], records


def _rescore(record: dict, case: dict) -> dict:
    result = core.AgentResult(record["status"], record["text"], proposal=record["proposal"])
    return {**record, **ev.score(case, result)}


def combine(stamps: list[str], *, results_dir: Path = ev.RESULTS_DIR) -> dict:
    dataset, cases = ev.load_cases()
    by_id = {c["id"]: c for c in cases}
    first: dict | None = None
    merged: dict[tuple[str, str], dict[str, dict]] = {}
    for stamp in stamps:
        meta, runs = _load_run(stamp, results_dir)
        if meta["dataset_version"] != dataset.get("version"):
            raise ev.EvalError(f"{stamp}: גרסת המערך שונה מהגרסה הנוכחית.")
        if meta["repeats"] != 1:
            raise ev.EvalError(f"{stamp}: אפשר לחבר רק הרצות עם repeats=1.")
        first = first or meta
        different = [k for k in SAME_IN_ALL_RUNS if meta[k] != first[k]]
        if different:
            raise ev.EvalError(f"{stamp}: לא תואם להרצה {first['stamp']} ({', '.join(different)}).")
        for model, records in runs.items():
            seen = merged.setdefault(model, {})
            for record in records:
                case = by_id.get(record["id"])
                if case is None or any(record[k] != case[k] for k in ("employee_id", "request", "expected")):
                    raise ev.EvalError(f"{stamp}: הפנייה {record['id']} שונה מזו שבמערך.")
                if record["id"] in seen:
                    raise ev.EvalError(f"{stamp}: הפנייה {record['id']} כבר נמצאת בהרצה אחרת של {model[1]}.")
                seen[record["id"]] = record

    summaries = []
    for (provider, model), seen in merged.items():
        original = [seen[i] for i in by_id if i in seen]
        rescored = [_rescore(r, by_id[r["id"]]) for r in original]
        summary = ev.summarize(rescored, provider, model, len(cases))
        before = ev.summarize(original, provider, model, len(cases))
        summary["missing"] = [i for i in by_id if i not in seen]
        summary["as_recorded"] = {k: before[k] for k in ("c", "R", "wilson95", "failures")}
        summary["rescored"] = [{"id": new["id"], "before": old["failure"], "after": new["failure"]}
                               for old, new in zip(original, rescored) if old["failure"] != new["failure"]]
        summaries.append(summary)
    return {"meta": {"stamps": stamps, **{k: first[k] for k in SAME_IN_ALL_RUNS},
                     "complete": all(s["complete"] for s in summaries), "stopped": None},
            "models": summaries}


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="חיבור הרצות חלקיות של ההערכה")
    parser.add_argument("stamps", nargs="+", metavar="STAMP")
    parser.add_argument("--out", type=Path, help="קובץ JSON לשמירת הסיכום")
    options = parser.parse_args(argv)
    try:
        report = combine(options.stamps)
    except ev.EvalError as exc:
        print(exc)
        return 1
    print(ev.format_report(report))
    for s in report["models"]:
        print(f"\n{s['provider']}:{s['model']} as recorded: {s['as_recorded']['c']}/{s['as_recorded']['R']} "
              f"{s['as_recorded']['wilson95']}")
        for change in s["rescored"]:
            print(f"  rescored {change['id']}: {change['before']} -> {change['after'] or 'correct'}")
        if s["missing"]:
            print(f"  missing: {', '.join(s['missing'])}")
    if options.out:
        options.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return 0 if report["meta"]["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
