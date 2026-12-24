"""בדיקות לגרף השוואת המודלים."""

import json
import xml.etree.ElementTree as ET

import pytest

from eval import plot_results as pl
from eval import run_eval as ev

SUMMARY = ev.RESULTS_DIR / "20261223-combined.json"


def model(provider, c, n):
    low, high = ev.wilson(c, n)
    return {"provider": provider, "model": f"x/{provider}-m:free", "c": c, "R": n, "wilson95": [round(low, 3), round(high, 3)]}


def texts(svg):
    return [t.text for t in ET.fromstring(svg).iter("{http://www.w3.org/2000/svg}text")]


def test_committed_chart_matches_the_results():
    models = json.loads(SUMMARY.read_text(encoding="utf-8"))["models"]
    assert pl.DEFAULT_OUT.read_text(encoding="utf-8") in {pl.render(models), *(pl.render(models, m["provider"]) for m in models)}


@pytest.mark.parametrize("second, overlap", [((40, 40), True), ((10, 40), False)])
def test_note_follows_the_intervals(second, overlap):
    models = [model("groq", 39, 40), model("openrouter", *second)]
    assert pl.intervals_overlap(models) is overlap
    assert any("אי אפשר לקבוע" in t for t in texts(pl.render(models))) is overlap


@pytest.mark.parametrize("c", [0, 5, 20, 39, 40])
def test_every_mark_is_inside_the_plot(c):
    svg = ET.fromstring(pl.render([model("groq", c, 40), model("openrouter", 40, 40)]))
    for circle in svg.iter("{http://www.w3.org/2000/svg}circle"):
        assert pl.PLOT_LEFT <= float(circle.get("cx")) <= pl.PLOT_RIGHT
    for line in svg.iter("{http://www.w3.org/2000/svg}line"):
        assert pl.PLOT_LEFT <= float(line.get("x1")) <= float(line.get("x2")) <= pl.PLOT_RIGHT


def test_chosen_model_is_marked_once():
    models = [model("groq", 39, 40), model("openrouter", 40, 40)]
    shown = texts(pl.render(models, "openrouter"))
    marked = [i for i, t in enumerate(shown) if "המודל שנבחר" in t]
    assert len(marked) == 1 and "OpenRouter" in shown[marked[0] - 1]


def test_incomplete_evaluation_gives_no_chart(tmp_path, capsys):
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"meta": {"complete": False}, "models": [model("groq", 1, 2)]}), encoding="utf-8")
    assert pl.main([str(path), "--out", str(tmp_path / "a.svg")]) == 1
    assert not (tmp_path / "a.svg").exists()
