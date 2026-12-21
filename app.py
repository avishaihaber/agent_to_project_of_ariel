"""ממשק Streamlit לסוכן הטריאז' של פניות IT.

הרצה מקומית:
    streamlit run app.py

הממשק רק מציג ושולח. כל ההחלטות נמצאות בסוכן (agent/core.py) ובכלים
(tools/it_tools.py). כרטיס נפתח רק אחרי לחיצה של הנציג על "אשר".
"""

from __future__ import annotations

import os

import streamlit as st
from dotenv import load_dotenv

from agent.core import PROVIDERS, ConfigError, Conversation, LLMConfig, load_config, make_client
from tools import it_tools

LANDING_PAGE_URL = ""  # יתמלא כשעמוד הנחיתה יעלה

# ---------- עיצוב: עברית מימין לשמאל ----------
# כל הטקסט מימין לשמאל. קוד ו-JSON נשארים משמאל לימין, אחרת הם לא קריאים.
RTL_CSS = """
<style>
html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"],
[data-testid="stMarkdownContainer"], .stTextInput, .stTextArea, .stSelectbox,
[data-testid="stChatMessage"], [data-testid="stExpander"], .stTabs, .stAlert {
    direction: rtl;
    text-align: right;
}
code, pre, [data-testid="stJson"], .stCode {
    direction: ltr;
    text-align: left;
}
</style>
"""


# ---------- בחירת מודל ----------

def available_models(env=None) -> list[tuple[str, LLMConfig]]:
    """המודלים שאפשר לבחור בסרגל הצד, הראשון הוא המומלץ.

    שם המודל והמפתח מגיעים רק ממשתני סביבה (או מ-Secrets בענן), לפי CLAUDE.md:
    - המודל הראשי: LLM_PROVIDER, LLM_MODEL, LLM_API_KEY.
    - מודל גיבוי, אופציונלי: LLM_BACKUP_PROVIDER, LLM_BACKUP_MODEL, LLM_BACKUP_API_KEY.
      משמש בהדגמה אם הספק הראשי מגיע למגבלת קריאות.
    """
    env = os.environ if env is None else env
    models = []
    try:
        main = load_config(env)
        models.append((f"{main.model} ({main.provider}) · מומלץ", main))
    except ConfigError:
        pass
    provider = env.get("LLM_BACKUP_PROVIDER", "").strip().lower()
    model = env.get("LLM_BACKUP_MODEL", "").strip()
    key = env.get("LLM_BACKUP_API_KEY", "").strip()
    if provider in PROVIDERS and model and key:
        models.append((f"{model} ({provider}) · גיבוי", LLMConfig(provider, model, key)))
    return models


def load_secrets_into_env() -> None:
    """בענן הערכים נשמרים ב-Secrets של Streamlit. מעתיקים אותם למשתני הסביבה,
    כדי שהקוד יעבוד באותה דרך גם מקומית (קובץ .env) וגם בענן."""
    try:
        for name, value in st.secrets.items():
            if isinstance(value, str) and name.startswith("LLM_"):
                os.environ.setdefault(name, value)
    except Exception:  # אין קובץ secrets: עובדים עם .env בלבד
        pass


# ---------- מצב השיחה ----------

def new_conversation(config: LLMConfig) -> None:
    """מתחיל שיחה חדשה: סוכן חדש והיסטוריה ריקה."""
    st.session_state.conversation = Conversation(make_client(config), config.model)
    st.session_state.model_label = (config.provider, config.model)
    st.session_state.history = []  # מה שמוצג במסך: הודעות הנציג ותשובות הסוכן


# ---------- חלקי המסך ----------

def sidebar(models: list[tuple[str, LLMConfig]]) -> LLMConfig | None:
    with st.sidebar:
        st.header("הגדרות")
        if not models:
            st.error("לא הוגדר מודל. יש להעתיק את ‎.env.example‎ לקובץ ‎.env‎ ולמלא "
                     "LLM_PROVIDER, LLM_MODEL ו-LLM_API_KEY.")
            return None
        labels = [label for label, _ in models]
        choice = st.selectbox("מודל", labels, index=0,
                              help="אם מופיעה הודעה על מגבלת קריאות, אפשר לעבור למודל אחר ולהמשיך.")
        config = dict(models)[choice]

        if st.button("שיחה חדשה", use_container_width=True):
            new_conversation(config)
            st.rerun()

        st.divider()
        st.caption("האפליקציה רצה בשכבה חינמית. אחרי זמן ללא שימוש היא נרדמת, "
                   "והטעינה הראשונה עשויה לקחת עשרות שניות.")
        if LANDING_PAGE_URL:
            st.markdown(f"[עמוד הפרויקט]({LANDING_PAGE_URL})")
        return config


def triage_tab() -> None:
    st.subheader("פנייה חדשה")
    st.info("כאן יופיע טופס הפנייה, כרטיס התוצאה והאישור לפתיחת כרטיס (שלב 2).")


def queue_tab() -> None:
    st.subheader("פניות פתוחות")
    st.info("כאן תופיע טבלת הפניות הפתוחות לפי עדיפות (שלב 4).")


def main() -> None:
    st.set_page_config(page_title="סוכן טריאז' IT", page_icon="🛠️", layout="wide")
    st.markdown(RTL_CSS, unsafe_allow_html=True)
    load_dotenv()  # מקומית: קורא את .env
    load_secrets_into_env()  # בענן: קורא את Secrets
    it_tools.use_working_copy()  # הכרטיסים שנפתחים בדמו לא משנים את data/tickets.csv

    st.title("סוכן טריאז' לפניות IT")
    st.caption("מזינים מספר עובד ותיאור תקלה. הסוכן מציע קטגוריה, עדיפות וצוות, "
               "וכרטיס נפתח רק אחרי אישור שלך.")

    models = available_models()
    config = sidebar(models)
    if config is None:
        return
    # שיחה חדשה כשאין שיחה, או כשהנציג החליף מודל
    if "conversation" not in st.session_state or st.session_state.model_label != (config.provider, config.model):
        new_conversation(config)

    triage, queue = st.tabs(["טריאז'", "תור פניות"])
    with triage:
        triage_tab()
    with queue:
        queue_tab()


if __name__ == "__main__":
    main()
