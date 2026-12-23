"""בדיקות טעינה ל-app.py עם AppTest של Streamlit: בלי דפדפן, בלי רשת ובלי מפתח API.

המודל מוחלף ב-FakeLLM מ-tests/fakes.py, והכרטיסים נכתבים לתיקייה זמנית.
"""

from pathlib import Path

import dotenv
import pytest
from streamlit.testing.v1 import AppTest

from agent import core
from tests.fakes import FakeLLM, PROPOSAL, vpn_script
from tools import it_tools

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = 30


@pytest.fixture
def app_env(monkeypatch, tmp_path):
    """סביבה נקייה: בלי .env של המפתח, ועותק עבודה של הנתונים בתיקייה זמנית."""
    for name in ("LLM_PROVIDER", "LLM_MODEL", "LLM_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY",
                 "LLM_BACKUP_PROVIDER", "LLM_BACKUP_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.setattr(it_tools, "RUNTIME_DIR", tmp_path)
    monkeypatch.setattr(it_tools, "DATA_DIR", it_tools.SOURCE_DIR)
    return monkeypatch


def with_fake_model(monkeypatch, script):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("LLM_MODEL", "fake-model")
    monkeypatch.setenv("GROQ_API_KEY", "fake-key")
    fake = FakeLLM(*script)
    monkeypatch.setattr(core, "make_client", lambda config, **kwargs: fake)
    return fake


def test_loads_without_model_and_shows_hebrew_error(app_env):
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    assert not at.exception
    assert at.error, "בלי מודל מוגדר צריכה להופיע הודעת שגיאה"
    assert "LLM_PROVIDER" in at.error[0].value


def test_loads_with_model_and_shows_queue(app_env):
    with_fake_model(app_env, [])
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    assert not at.exception
    assert [tab.label for tab in at.tabs] == ["טריאז'", "תור פניות"]
    assert len(at.dataframe) == 1  # רק טבלת התור, עדיין אין פניות דומות
    assert at.metric[0].value == str(len(it_tools.get_open_tickets()["tickets"]))


def test_vpn_proposal_then_approve_creates_ticket(app_env):
    with_fake_model(app_env, vpn_script())
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    before = int(at.metric[0].value)

    at.text_input[0].input("2041")
    at.text_area[0].input("ה-VPN לא מתחבר מהבוקר, מקבל שגיאת timeout")
    next(b for b in at.button if b.label == "שלח לסוכן").click()
    at.run()
    assert not at.exception
    assert any(b.label == "✅ אשר ופתח כרטיס" for b in at.button)

    next(b for b in at.button if b.label == "✅ אשר ופתח כרטיס").click()
    at.run()
    assert not at.exception
    assert int(at.metric[0].value) == before + 1
    queue = at.dataframe[-1].value  # הטבלה האחרונה בעמוד היא תור הפניות
    assert (queue["תקציר"] == PROPOSAL["summary"]).sum() == 1


def test_queue_flags_team_that_does_not_match_category(app_env):
    with_fake_model(app_env, [])
    it_tools.use_working_copy()
    it_tools.create_ticket("2038", "hardware", "P3", "App Support", "המדפסת תוקעת נייר")
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    assert not at.exception
    teams = at.dataframe[-1].value["צוות"]
    assert teams.str.contains("⚠️").sum() == 1
    assert any("TCK-" in caption.value and "App Support" in caption.value for caption in at.caption)
