"""ממשק Streamlit לסוכן הטריאז' של פניות IT.

הרצה מקומית:
    streamlit run app.py

הממשק רק מציג ושולח. כל ההחלטות נמצאות בסוכן (agent/core.py) ובכלים
(tools/it_tools.py). כרטיס נפתח רק אחרי לחיצה של הנציג על "אשר".
"""

from __future__ import annotations

import json
import os
from datetime import datetime

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from agent.core import CATEGORY_TEAMS, ConfigError, Conversation, LLMConfig, config_for, make_client
from tools import it_tools

LANDING_PAGE_URL = "https://avishaihaber.github.io/agent_to_project_of_ariel/"
EDITS_LOG = it_tools.RUNTIME_DIR / "proposal_edits.jsonl"  # הצעת הסוכן מול מה שהנציג אישר, לדוח

# חמש דוגמאות שמראות את כל הטווח. מספרי העובדים והתיאורים מתוך eval/dataset.json
EXAMPLES = [
    ("תקלה רחבה: VPN", "2041", "ה-VPN לא מתחבר מהבוקר, מקבל שגיאת timeout"),
    ("תקלה רגילה: מדפסת", "2038", "המדפסת בקומה 3 תוקעת נייר כל כמה דפים"),
    ("אבטחה: מייל חשוד", "2003", "קיבלתי מייל שנראה כאילו הגיע מהבנק, ומבקש ללחוץ על קישור ולעדכן פרטים"),
    ("עובד לא קיים", "9999", "המדפסת לא מדפיסה"),
    ("שאלה מחוץ לתחום", "2056", "מתי יגיע לי מחשב חדש?"),
]

# צבע כרטיס התוצאה לפי עדיפות (CLAUDE.md): רקע, מסגרת, טקסט
PRIORITY_COLORS = {
    "P1": ("#fde8e8", "#d93025", "דחוף: מחלקה מושבתת או אירוע אבטחה"),
    "P2": ("#fff0e0", "#f08c00", "עובד לא יכול לעבוד"),
    "P3": ("#fff9db", "#e6b800", "אפשר לעבוד, בקושי"),
    "P4": ("#f1f3f4", "#80868b", "בקשה, לא תקלה"),
}
CATEGORY_NAMES = {"network": "רשת", "hardware": "חומרה", "software": "תוכנה",
                  "access": "הרשאות וגישה", "security": "אבטחת מידע"}
TOOL_NAMES = {"get_employee": "בדיקת פרטי העובד", "search_kb": "חיפוש במאגר הידע",
              "get_open_tickets": "בדיקת פניות פתוחות", "create_ticket": "הצעת כרטיס"}
ERROR_STATUSES = {"error", "rate_limited", "max_steps", "empty"}

# ---------- עיצוב: עברית מימין לשמאל ----------
# כל הטקסט מימין לשמאל. קוד ו-JSON נשארים משמאל לימין, אחרת הם לא קריאים.
RTL_CSS = """
<style>
[data-testid="stMain"], [data-testid="stSidebarUserContent"],
[data-testid="stMarkdownContainer"], .stTextInput, .stTextArea, .stSelectbox,
[data-testid="stChatMessage"], [data-testid="stExpander"], .stTabs, .stAlert,
[data-testid="stCaptionContainer"] {
    direction: rtl;
    text-align: right;
}
code, pre, [data-testid="stJson"], .stCode, [data-testid="stVegaLiteChart"] {
    direction: ltr;
    text-align: left;
}
</style>
"""


# ---------- בחירת מודל ----------

def available_models(env=None) -> tuple[list[tuple[str, LLMConfig]], str]:
    """המודלים שאפשר לבחור בסרגל הצד, הראשון הוא המומלץ. מחזיר גם הודעת שגיאה בעברית.

    שם המודל והמפתח מגיעים רק ממשתני סביבה (או מ-Secrets בענן), לפי CLAUDE.md:
    - המודל הראשי: LLM_PROVIDER ו-LLM_MODEL.
    - מודל גיבוי, אופציונלי: LLM_BACKUP_PROVIDER ו-LLM_BACKUP_MODEL. משמש בהדגמה אם הספק
      הראשי מגיע למגבלת קריאות.
    את המפתח של כל ספק מוצא core.config_for: GROQ_API_KEY או OPENROUTER_API_KEY, ואם אין,
    LLM_API_KEY לספק הראשי.
    """
    env = os.environ if env is None else env
    models, problems = [], []
    for role, label in (("LLM", "מומלץ"), ("LLM_BACKUP", "גיבוי")):
        provider = env.get(f"{role}_PROVIDER", "").strip()
        model = env.get(f"{role}_MODEL", "").strip()
        if role == "LLM_BACKUP" and not (provider or model):
            continue  # אין מודל גיבוי, וזה בסדר
        if not (provider and model):
            problems.append(f"חסרים {role}_PROVIDER או {role}_MODEL. יש להעתיק את .env.example ל-.env ולמלא ערכים.")
            continue
        try:
            config = config_for(provider, model, env)
        except ConfigError as exc:
            problems.append(str(exc))  # ההודעה כבר בעברית ואומרת מה חסר או שגוי
            continue
        models.append((f"{config.model} ({config.provider}) · {label}", config))
    return models, " ".join(problems)


def load_secrets_into_env() -> None:
    """בענן הערכים נשמרים ב-Secrets של Streamlit. מעתיקים אותם למשתני הסביבה,
    כדי שהקוד יעבוד באותה דרך גם מקומית (קובץ .env) וגם בענן.

    דורסים ערך קיים, כדי ששינוי ב-Secrets ייכנס לתוקף בלי להפעיל את האפליקציה מחדש."""
    try:
        for name, value in st.secrets.items():
            if isinstance(value, str) and (name.startswith("LLM_") or name.endswith("_API_KEY")):
                os.environ[name] = value
    except Exception:  # אין קובץ secrets: עובדים עם .env בלבד
        pass


# ---------- מצב השיחה ----------

def new_conversation(config: LLMConfig) -> None:
    """מתחיל שיחה חדשה: סוכן חדש והיסטוריה ריקה."""
    st.session_state.conversation = Conversation(make_client(config), config.model)
    st.session_state.model_label = (config.provider, config.model)
    st.session_state.history = []  # מה שמוצג במסך: הודעות הנציג ותשובות הסוכן
    st.session_state.proposal_context = []  # שלבי הסוכן של ההצעה הפתוחה


# ---------- חלקי המסך ----------

def sidebar(models: list[tuple[str, LLMConfig]], problem: str = "") -> LLMConfig | None:
    with st.sidebar:
        st.header("הגדרות")
        if not models:
            st.error(problem or "לא הוגדר מודל. יש להעתיק את ‎.env.example‎ לקובץ ‎.env‎ ולמלא "
                     "LLM_PROVIDER, LLM_MODEL ו-LLM_API_KEY.")
            return None
        if problem:  # לפחות מודל אחד עובד, ומודל אחר (ראשי או גיבוי) לא הוגדר עד הסוף
            st.warning(problem)
        labels = [label for label, _ in models]
        choice = st.selectbox("מודל", labels, index=0,
                              help="אם מופיעה הודעה על מגבלת קריאות, אפשר לעבור למודל אחר ולהמשיך.")
        config = dict(models)[choice]

        if st.button("שיחה חדשה", width="stretch"):
            new_conversation(config)
            st.rerun()

        st.divider()
        st.caption("האפליקציה רצה בשכבה חינמית. אחרי זמן ללא שימוש היא נרדמת, "
                   "והטעינה הראשונה עשויה לקחת עשרות שניות.")
        if LANDING_PAGE_URL:
            st.markdown(f"[עמוד הפרויקט]({LANDING_PAGE_URL})")
        return config


# ---------- שליחה לסוכן ----------

def send(text: str, employee_id: str | None) -> None:
    """שולח פנייה לסוכן ושומר את התשובה בהיסטוריה. לעולם לא זורק שגיאה למסך."""
    text = (text or "").strip()
    employee_id = (employee_id or "").strip() or None
    if not text:
        st.warning("יש לכתוב תיאור של הפנייה.")
        return
    shown = f"עובד {employee_id}: {text}" if employee_id else text
    st.session_state.history.append({"role": "user", "text": shown})

    conversation: Conversation = st.session_state.conversation
    with st.spinner("הסוכן בודק..."):
        result = _ask(conversation, text, employee_id)
    _add_answer(result, result.trace)


def _ask(conversation: Conversation, text: str, employee_id: str | None):
    """שולח לסוכן ומחזיר תוצאה עם הודעה ברורה בעברית.

    אין כאן ניסיון חוזר אחרי 429: הלקוח מ-make_client כבר מנסה שוב כל קריאה שנחסמה,
    לפי הזמן שהספק מבקש. התחלת הסבב מחדש הייתה שולחת את כל הטוקנים שוב, ועלולה
    לשבור את ההיסטוריה כשהייתה הצעה פתוחה (הערה מהסקירה של #12).
    """
    try:
        result = conversation.ask(text, employee_id)
        if result.status == "rate_limited":
            result.text = "הגענו למגבלת הקריאות של הספק. נסו שוב בעוד דקה, או החליפו מודל בסרגל הצד."
        elif result.status in ("answer", "empty") and not result.text:
            result.status, result.text = "empty", "הסוכן החזיר תשובה ריקה. כדאי לנסח את הפנייה מחדש או להחליף מודל."
        return result
    except Exception:  # רשת ביטחון: הנציג רואה הודעה בעברית, לא traceback
        from agent.core import AgentResult
        return AgentResult("error", "אירעה שגיאה לא צפויה. כדאי לנסות שוב, או להתחיל שיחה חדשה.")


def _add_answer(result, context: list[dict]) -> None:
    """שומר תשובה בהיסטוריה, יחד עם מה שצריך כדי להציג אותה בדיוק כך גם בהמשך.

    context: שלבי הסוכן שמהם בונים את הכרטיס (פרטי עובד, מאמר, תקלה רחבה).
    similar: הפניות הדומות ברגע התשובה. נשמרות פעם אחת, כדי שכרטיס ישן לא ישתנה
    אחרי שנפתח כרטיס חדש, והכרטיס החדש לא יופיע כ"פנייה דומה" להצעה של עצמו.
    """
    similar = None
    if result.proposal:
        employee = _tool_result(context, "get_employee") or {}
        similar = similar_tickets(employee, result.proposal)
        if result.status == "pending_confirmation":
            st.session_state.proposal_context = context
    st.session_state.history.append({"role": "assistant", "result": result, "context": context, "similar": similar})


def decide(approved: bool, proposal: dict, edits: dict) -> None:
    """ההחלטה של הנציג. רק כאן נפתח כרטיס, ורק אחרי לחיצה על "אשר"."""
    conversation: Conversation = st.session_state.conversation
    changed = {k: v for k, v in edits.items() if v != proposal.get(k)}
    try:
        result = conversation.decide(approved=approved, edits=changed)
    except Exception:
        from agent.core import AgentResult
        result = AgentResult("error", "אירעה שגיאה לא צפויה, והכרטיס לא נפתח. כדאי לנסות שוב.")
    if approved and result.status == "created":
        _log_edits(proposal, {**proposal, **changed})
    # כשהכתיבה נכשלה, ההצעה מוצגת שוב עם פרטי ההצעה המקורית (עובד, מחלקה, תקלה רחבה)
    context = st.session_state.get("proposal_context", []) + result.trace
    _add_answer(result, context)


def _log_edits(proposal: dict, final: dict) -> None:
    """שומר את ההצעה המקורית מול מה שנפתח בפועל. נתון לדוח: כמה פעמים הנציג תיקן את הסוכן."""
    record = {"time": datetime.now().isoformat(timespec="seconds"), "model": st.session_state.model_label[1],
              "proposal": proposal, "final": final,
              "changed": sorted(k for k in final if final.get(k) != proposal.get(k))}
    try:
        with EDITS_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        pass  # הלוג לא חשוב מספיק כדי לעצור את הנציג


# ---------- תצוגת תוצאה ----------

def _tool_result(trace: list[dict], name: str):
    """התוצאה האחרונה של כלי מסוים מתוך שלבי הסוכן, או None."""
    for step in reversed(trace):
        if step["tool"] == name and not (isinstance(step["result"], dict) and "error" in step["result"]):
            return step["result"]
    return None


def show_result(entry: dict, *, is_latest: bool) -> None:
    result = entry["result"]
    if result.status in ERROR_STATUSES:
        st.error(result.text)
    elif result.status == "created":
        st.success(result.text)
    elif result.status == "cancelled":
        st.info(result.text)
    elif result.text and result.text != (result.proposal or {}).get("reason"):
        st.markdown(result.text)  # כשהטקסט הוא בדיוק הנימוק, הוא מוצג בכרטיס ולא פעמיים

    if result.proposal and result.status in ("pending_confirmation", "error"):
        # error עם הצעה: create_ticket נכשל אחרי אישור. ההצעה עדיין פתוחה, אפשר לתקן ולאשר שוב
        show_proposal(result.proposal, entry.get("context", result.trace), entry.get("similar") or [],
                      is_latest=is_latest)

    if result.trace:
        show_steps(result.trace)


def show_proposal(proposal: dict, context: list[dict], similar: list[dict], *, is_latest: bool) -> None:
    employee = _tool_result(context, "get_employee") or {}
    tickets = _tool_result(context, "get_open_tickets") or {}

    # פס אדום: מחלקת העובד מופיעה ב-suspected_outages באותה קטגוריה
    for outage in tickets.get("suspected_outages", []):
        if outage.get("department") == employee.get("department") and outage.get("category") == proposal.get("category"):
            st.error(f"🚨 חשד לתקלה רחבה: {outage['employees_affected']} עובדים במחלקת "
                     f"{outage['department']} פתחו פנייה באותה קטגוריה בשעה האחרונה.")

    priority = proposal.get("priority", "")
    background, border, meaning = PRIORITY_COLORS.get(priority, PRIORITY_COLORS["P4"])
    category = proposal.get("category", "")
    reason = proposal.get("reason") or ""
    reason_html = f"<p style='margin:8px 0 0'><b>נימוק:</b> {_escape(reason)}</p>" if reason else ""
    st.markdown(f"""
<div style="background:{background};border-right:8px solid {border};border-radius:8px;padding:14px 18px;margin:8px 0;direction:rtl;text-align:right">
  <div style="font-size:1.3em;font-weight:700">{_escape(priority)} · {_escape(meaning)}</div>
  <p style="margin:8px 0 0"><b>קטגוריה:</b> {_escape(CATEGORY_NAMES.get(category, category))} ({_escape(category)})
     &nbsp;|&nbsp; <b>צוות:</b> {_escape(proposal.get('team', ''))}
     &nbsp;|&nbsp; <b>עובד:</b> {_escape(employee.get('name', proposal.get('employee_id', '')))}, {_escape(employee.get('department', ''))}</p>
  <p style="margin:8px 0 0"><b>תקציר:</b> {_escape(proposal.get('summary', ''))}</p>
  {reason_html}
</div>""", unsafe_allow_html=True)

    # "נסו קודם": המאמר שהסוכן בחר, או הראשון בתוצאות החיפוש
    articles = _tool_result(context, "search_kb") or []
    if isinstance(articles, list) and articles:
        article = next((a for a in articles if a.get("id") == proposal.get("kb_id")), articles[0])
        with st.container(border=True):
            st.markdown(f"**💡 נסו קודם: {article.get('title', '')}** ({article.get('id', '')})")
            st.markdown(article.get("solution", ""))

    if similar:
        st.markdown(f"**פניות פתוחות דומות ({len(similar)})**")
        columns = {"ticket_id": "מספר", "created_at": "נפתחה", "department": "מחלקה",
                   "priority": "עדיפות", "summary": "תקציר", "employee_id": "עובד"}
        table = pd.DataFrame(similar)[list(columns)].rename(columns=columns)
        st.dataframe(table, hide_index=True, width="stretch")

    if is_latest and st.session_state.conversation.pending:
        approval_form(proposal)


def similar_tickets(employee: dict, proposal: dict) -> list[dict]:
    """פניות פתוחות באותה קטגוריה: של העובד עצמו או של אנשים מהמחלקה שלו.

    קריאה ישירה לכלי קריאה בלבד, רק לתצוגה. לא משנה כלום בנתונים.
    """
    found = it_tools.get_open_tickets(category=proposal.get("category"))
    if not isinstance(found, dict) or "error" in found:
        return []
    return [t for t in found["tickets"]
            if t.get("employee_id") == proposal.get("employee_id")
            or (employee.get("department") and t.get("department") == employee.get("department"))]


def approval_form(proposal: dict) -> None:
    """כרטיס עריכה: הנציג יכול לשנות כל שדה לפני שהכרטיס נפתח."""
    with st.form("approve", border=True):
        st.markdown("**לפני פתיחת הכרטיס אפשר לערוך את השדות**")
        col1, col2, col3 = st.columns(3)
        category = col1.selectbox("קטגוריה", it_tools.CATEGORIES, index=_index(it_tools.CATEGORIES, proposal.get("category")),
                                  format_func=lambda c: f"{CATEGORY_NAMES[c]} ({c})")
        priority = col2.selectbox("עדיפות", it_tools.PRIORITIES, index=_index(it_tools.PRIORITIES, proposal.get("priority")))
        team = col3.selectbox("צוות מטפל", it_tools.TEAMS, index=_index(it_tools.TEAMS, proposal.get("team")))
        summary = st.text_area("תקציר", value=proposal.get("summary", ""), height=80)
        mismatch_ok = st.checkbox("הצוות לא תואם לקטגוריה, ובכל זאת לפתוח", value=False,
                                  help="לפי CLAUDE.md הצוות נגזר מהקטגוריה. סמנו רק אם זה מכוון.")
        approve_col, cancel_col = st.columns(2)
        approve = approve_col.form_submit_button("✅ אשר ופתח כרטיס", type="primary", width="stretch")
        cancel = cancel_col.form_submit_button("❌ בטל", width="stretch")
    edits = {"category": category, "priority": priority, "team": team, "summary": summary.strip()}
    expected = CATEGORY_TEAMS.get(category)
    if approve and team != expected and not mismatch_ok:
        st.warning(f"לקטגוריה {CATEGORY_NAMES[category]} מתאים הצוות {expected}, ונבחר {team}. "
                   "אפשר לתקן את הצוות, או לסמן את התיבה ולאשר שוב.")
        return
    if approve or cancel:
        decide(approve, proposal, edits)
        st.rerun()


def show_steps(trace: list[dict]) -> None:
    """כל כלי שהסוכן קרא לו, עם הארגומנטים והתוצאה."""
    with st.expander(f"שלבי הסוכן ({len(trace)})"):
        for number, step in enumerate(trace, start=1):
            st.markdown(f"**{number}. {TOOL_NAMES.get(step['tool'], step['tool'])}** (`{step['tool']}`)")
            st.caption("ארגומנטים")
            st.json(step["args"], expanded=False)
            st.caption("תוצאה")
            st.json(step["result"], expanded=False)


def _index(options, value) -> int:
    return options.index(value) if value in options else 0


def _escape(text) -> str:
    """טקסט מהמודל או מהנתונים נכנס ל-HTML, ולכן מנטרלים בו תגיות."""
    import html
    return html.escape(str(text or ""))


# ---------- לשונית הטריאז' ----------

def triage_tab() -> None:
    st.markdown("**דוגמאות להדגמה**")
    columns = st.columns(len(EXAMPLES))
    for column, (label, employee_id, text) in zip(columns, EXAMPLES):
        if column.button(label, width="stretch"):
            send(text, employee_id)

    with st.form("request", clear_on_submit=True):
        col_id, col_text = st.columns([1, 4])
        employee_id = col_id.text_input("מספר עובד", placeholder="למשל 2041")
        text = col_text.text_area("תיאור הפנייה", placeholder="מה קרה? למשל: ה-VPN לא מתחבר מהבוקר", height=80)
        submitted = st.form_submit_button("שלח לסוכן", type="primary")
    if submitted:
        send(text, employee_id)

    history = st.session_state.history
    if not history:
        st.caption("עדיין אין פניות בשיחה. אפשר להתחיל מאחת הדוגמאות.")
    for position, entry in enumerate(history):
        if entry["role"] == "user":
            with st.chat_message("user"):
                st.markdown(entry["text"])
        else:
            with st.chat_message("assistant"):
                show_result(entry, is_latest=position == len(history) - 1)

    # שאלות הבהרה ותשובות המשך, באותה שיחה ועל אותו עובד
    follow_up = st.chat_input("תשובה לסוכן או שאלת המשך")
    if follow_up:
        send(follow_up, None)
        st.rerun()


def load_queue() -> pd.DataFrame | None:
    """הפניות הפתוחות מעותק העבודה, ממוינות לפי עדיפות ואז לפי זמן פתיחה (הוותיקה קודם)."""
    try:
        tickets = pd.read_csv(it_tools.DATA_DIR / "tickets.csv", dtype=str).fillna("")
    except (OSError, ValueError):
        return None
    queue = tickets[tickets["status"] == "open"]
    return queue.sort_values(["priority", "created_at"]).reset_index(drop=True)


def queue_tab() -> None:
    queue = load_queue()
    if queue is None:
        st.error("לא הצלחתי לקרוא את קובץ הפניות. כדאי לרענן את העמוד.")
        return

    counts = queue["priority"].value_counts()
    columns = st.columns(len(it_tools.PRIORITIES) + 1)
    columns[0].metric("פניות פתוחות", len(queue))
    for column, priority in zip(columns[1:], it_tools.PRIORITIES):
        column.metric(priority, int(counts.get(priority, 0)))

    # בלי עמודת קטגוריה: הצוות נגזר ממנה, והטבלה צרה מספיק כדי שהתקציר לא ייחתך.
    # נציג יכול לאשר צוות שלא תואם לקטגוריה. השורות האלה מסומנות ב-⚠️, והפירוט מופיע מעל הטבלה
    names = {"ticket_id": "מספר", "priority": "עדיפות", "created_at": "נפתחה", "team": "צוות",
             "department": "מחלקה", "employee_id": "עובד", "summary": "תקציר"}
    table = queue[list(names)].rename(columns=names)
    mismatch = queue["team"] != queue["category"].map(CATEGORY_TEAMS)
    table.loc[mismatch, "צוות"] = "⚠️ " + queue["team"]
    for _, ticket in queue[mismatch].iterrows():
        category = CATEGORY_NAMES.get(ticket["category"], ticket["category"])
        st.caption(f"⚠️ {ticket['ticket_id']}: הקטגוריה {category}, אבל הצוות {ticket['team']}. "
                   "הנציג אישר כך.")

    def color(row):
        background = PRIORITY_COLORS.get(row["עדיפות"], PRIORITY_COLORS["P4"])[0]
        return [f"background-color: {background}"] * len(row)

    st.dataframe(table.style.apply(color, axis=1), hide_index=True, width="stretch")

    st.markdown("**פניות פתוחות לפי צוות**")
    by_team = queue["team"].value_counts().reindex(it_tools.TEAMS, fill_value=0)
    st.bar_chart(by_team, x_label="צוות", y_label="פניות פתוחות", horizontal=True)

    with st.expander("איפוס התור"):
        st.caption("מחזיר את התור למצב המקורי של הנתונים, מוחק כרטיסים שנפתחו בהדגמה, ומתחיל שיחה חדשה. "
                   "בענן כל המבקרים חולקים את אותו תור, ולכן האיפוס מוחק גם כרטיסים שאחרים פתחו.")
        if st.button("אפס את התור"):
            it_tools.use_working_copy(reset=True)
            # השיחה הקודמת מציגה כרטיסים שכבר לא קיימים, ולכן מתחילים שיחה חדשה
            del st.session_state["conversation"]
            st.rerun()


def main() -> None:
    st.set_page_config(page_title="סוכן טריאז' IT", page_icon="🛠️", layout="wide")
    st.markdown(RTL_CSS, unsafe_allow_html=True)
    load_dotenv()  # מקומית: קורא את .env
    load_secrets_into_env()  # בענן: קורא את Secrets
    it_tools.use_working_copy()  # הכרטיסים שנפתחים בדמו לא משנים את data/tickets.csv

    st.title("סוכן טריאז' לפניות IT")
    st.caption("מזינים מספר עובד ותיאור תקלה. הסוכן מציע קטגוריה, עדיפות וצוות, "
               "וכרטיס נפתח רק אחרי אישור שלך.")

    models, problem = available_models()
    config = sidebar(models, problem)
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
