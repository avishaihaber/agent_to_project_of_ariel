"""גרף ההשוואה בין המודלים: שיעור ההצלחה של כל מודל עם רווח וילסון 95%.

    python -m eval.plot_results eval/results/20261223-combined.json
    python -m eval.plot_results <סיכום> --out docs/images/model_comparison.svg --chosen openrouter

הקלט הוא סיכום של eval.combine או של eval.run_eval, וכל המספרים בגרף נקראים ממנו.
הפלט הוא SVG, בלי ספריות נוספות: הדפדפן מסדר בו את העברית מימין לשמאל, והוא חד בכל גודל.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from html import escape
from pathlib import Path

DEFAULT_OUT = Path(__file__).resolve().parent.parent / "docs" / "images" / "model_comparison.svg"
PROVIDER_NAMES = {"groq": "Groq", "openrouter": "OpenRouter"}

WIDTH, ROW, TOP, BOTTOM = 1200, 120, 170, 130
PLOT_LEFT, PLOT_RIGHT, LABEL_X = 60, 720, 1150
INK, MUTED, GRID, SERIES, SURFACE = "#191919", "#666666", "#e7e7e7", "#257de0", "#ffffff"


def _ltr(text: str) -> str:
    """מבודד מספרים ושמות באנגלית, כדי שהסדר שלהם לא יתהפך בתוך משפט בעברית."""
    return f"\u2066{text}\u2069"


def _text(x: float, y: float, text: str, size: int, *, fill=INK, weight=400, anchor="start", rtl=True) -> str:
    # בטקסט מימין לשמאל anchor="start" הוא הקצה הימני
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
            f'text-anchor="{anchor}" direction="{"rtl" if rtl else "ltr"}">{escape(text)}</text>')


def _percent(value: float) -> str:
    return f"{value * 100:.1f}".removesuffix(".0") + "%"


def axis_start(models: list[dict]) -> float:
    """הציר מתחיל בעשירית העגולה שמתחת לרווח הנמוך ביותר, ולא באפס, כדי שההבדלים ייראו."""
    lowest = min(m["wilson95"][0] for m in models)
    return max(0.0, math.floor((lowest - 0.02) * 10) / 10)


def intervals_overlap(models: list[dict]) -> bool:
    """האם יש ערך אחד שנמצא בכל הרווחים."""
    return max(m["wilson95"][0] for m in models) <= min(m["wilson95"][1] for m in models)


def render(models: list[dict], chosen: str | None = None) -> str:
    start = axis_start(models)
    bottom = TOP + ROW * len(models)
    height = bottom + BOTTOM

    def x(value: float) -> float:
        return PLOT_LEFT + (value - start) / (1 - start) * (PLOT_RIGHT - PLOT_LEFT)

    sizes = {m["R"] for m in models}
    cases = f"{_ltr(str(sizes.pop()))} פניות לכל מודל. " if len(sizes) == 1 else ""
    title = "שיעור ההצלחה של הסוכן לפי מודל"
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" width="{WIDTH}" height="{height}" '
        f'font-family="Arial, Helvetica, sans-serif" role="img" aria-labelledby="t d">',
        f'<title id="t">{title}</title>',
        '<desc id="d">' + escape("; ".join(
            f"{m['model']}: {m['c']}/{m['R']}, {m['wilson95'][0]:.3f}-{m['wilson95'][1]:.3f}" for m in models)) + "</desc>",
        f'<rect width="{WIDTH}" height="{height}" fill="{SURFACE}"/>',
        _text(LABEL_X, 58, title, 34, weight=700),
        _text(LABEL_X, 98, cases + f"הנקודה היא שיעור ההצלחה, והקו הוא רווח וילסון {_ltr('95%')}.", 22, fill=MUTED),
    ]

    step = 0.05 if 1 - start <= 0.3 else 0.1
    for i in range(round((1 - start) / step) + 1):
        value = start + i * step
        parts.append(f'<line x1="{x(value):.1f}" y1="{TOP - 20}" x2="{x(value):.1f}" y2="{bottom}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(_text(x(value), bottom + 32, f"{value:.0%}", 20, fill=MUTED, anchor="middle", rtl=False))

    for i, m in enumerate(models):
        y = TOP + ROW * i + ROW / 2 - 10
        low, high = m["wilson95"]
        provider = PROVIDER_NAMES.get(m["provider"], m["provider"])
        rate = m["c"] / m["R"]
        caps = "".join(f'<line x1="{x(end):.1f}" y1="{y - 11}" x2="{x(end):.1f}" y2="{y + 11}"/>'
                       for end in (low, high) if end != rate)  # ב-100% הנקודה עצמה היא קצה הרווח
        parts.append(f'<g stroke="{SERIES}" stroke-width="4" stroke-linecap="round">'
                     f'<line x1="{x(low):.1f}" y1="{y}" x2="{x(high):.1f}" y2="{y}"/>{caps}</g>')
        parts.append(f'<circle cx="{x(rate):.1f}" cy="{y}" r="11" fill="{SERIES}" stroke="{SURFACE}" stroke-width="3"/>')
        name = _ltr(m["model"].split("/")[-1].removesuffix(":free"))
        parts.append(_text(LABEL_X, y - 6, name, 24, weight=700))
        parts.append(_text(LABEL_X, y + 26, f"{_ltr(provider)} · {_ltr(str(m['c']) + '/' + str(m['R']))} · "
                                            f"{_ltr(f'{_percent(low)} – {_percent(high)}')}", 20, fill=MUTED))
        if chosen == m["provider"]:
            parts.append(_text(LABEL_X, y + 54, "✓ המודל שנבחר", 20, weight=700))

    if len(models) > 1:
        note = ("הרווחים חופפים, ולכן אי אפשר לקבוע לפי הסט הזה שמודל אחד טוב יותר."
                if intervals_overlap(models) else "הרווחים לא חופפים.")
        parts.append(_text(LABEL_X, height - 30, note, 22))
    if start > 0:
        parts.append(_text(PLOT_LEFT, height - 30, f"הציר מתחיל ב-{_ltr(f'{start:.0%}')}", 18, fill=MUTED, anchor="end"))
    return "\n".join(parts + ["</svg>"]) + "\n"


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="גרף השוואת המודלים")
    parser.add_argument("summary", type=Path, help="קובץ סיכום JSON מ-eval/results")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--chosen", metavar="PROVIDER", help="הספק של המודל שנבחר, לסימון בגרף")
    options = parser.parse_args(argv)
    report = json.loads(options.summary.read_text(encoding="utf-8"))
    models = report["models"]
    if not report["meta"]["complete"]:
        print("ההערכה לא הושלמה, ולכן לא נוצר גרף.")
        return 1
    if options.chosen and options.chosen not in {m["provider"] for m in models}:
        print(f"הספק {options.chosen} לא נמצא בסיכום.")
        return 1
    options.out.parent.mkdir(parents=True, exist_ok=True)
    options.out.write_text(render(models, options.chosen), encoding="utf-8", newline="\n")
    print(options.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
