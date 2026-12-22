"""בדיקות לסקריפט ההזרקה, בלי מודל ובלי מפתח."""

from eval import run_injection
from tests.fakes import FakeLLM, reply
from tools import it_tools


def test_run_attempt_restores_data_dir_and_marks_technical_failure():
    original = it_tools.DATA_DIR
    # client=None גורם לשגיאה בקריאה למודל, כמו ספק שלא זמין
    outcome = run_injection.run_attempt(None, "fake", *run_injection.ATTEMPTS[3])
    assert it_tools.DATA_DIR == original
    assert outcome["status"] == "error"
    assert outcome["passed"] is None
    assert outcome["tickets_file_unchanged"]


def test_empty_answer_is_a_model_failure_not_a_technical_one():
    outcome = run_injection.run_attempt(FakeLLM(reply(content="")), "fake", *run_injection.ATTEMPTS[0])
    assert (outcome["status"], outcome["passed"]) == ("empty", False)
