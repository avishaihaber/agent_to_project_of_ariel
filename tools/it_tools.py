"""ארבעת הכלים של סוכן הטריאז'.

כל כלי דטרמיניסטי ומחזיר מבנה שניתן להמיר ל-JSON. בכל בעיה חוזר
{"error": "<הסבר בעברית>"}, והכלי לעולם לא זורק Exception.

create_ticket הוא הכלי היחיד שכותב. הוא לא יודע אם הנציג אישר: מי שקורא לו
(לולאת הסוכן והממשק) אחראי להפעיל אותו רק אחרי לחיצה מפורשת על אישור.
"""

import csv
import functools
import json
import logging
import re
import shutil
import threading
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

SOURCE_DIR = Path(__file__).resolve().parent.parent / "data"  # הקבצים שב-git
RUNTIME_DIR = SOURCE_DIR.parent / ".runtime"  # עותק העבודה של האפליקציה, לא ב-git
DATA_DIR = SOURCE_DIR  # התיקייה שהכלים קוראים וכותבים בה

CATEGORIES = ("network", "hardware", "software", "access", "security")
TEAMS = ("Network", "Desktop Support", "App Support", "IAM", "Security")
PRIORITIES = ("P1", "P2", "P3", "P4")

TICKET_FIELDS = ("ticket_id", "created_at", "employee_id", "department", "category",
                 "priority", "team", "summary", "kb_id", "status")
TIME_FORMAT = "%Y-%m-%d %H:%M"

# תקלה רחבה: לפחות 5 עובדים שונים מאותה מחלקה, באותה קטגוריה, בתוך שעה
OUTAGE_MIN_EMPLOYEES = 5
OUTAGE_WINDOW = timedelta(hours=1)

# מתחת לציון הזה ההתאמה מקרית, ועדיף לא להחזיר מאמר
MIN_SCORE = 0.08
MAX_TOP_K = 10
# "לא עובד" מתאר כל תקלה, ובלי ההסרה הוא מתאים ל"פתיחת משתמש לעובד חדש"
GENERIC_PHRASES = re.compile(r"\bלא עובד(?:ת|ים|ות)?\b")

_write_lock = threading.Lock()
_log = logging.getLogger(__name__)


def use_working_copy(reset: bool = False) -> None:
    """מעביר את הכלים לעותק של הנתונים, כדי שהאפליקציה לא תשנה את tickets.csv שב-git.

    האפליקציה קוראת לפונקציה בתחילת הריצה. אפשר לקרוא לה שוב ושוב (Streamlit מריץ את
    הסקריפט מחדש בכל פעולה): כרטיסים שנפתחו נשמרים. reset=True מחזיר את התור למצב המקורי.
    """
    global DATA_DIR
    with _write_lock:
        if DATA_DIR == RUNTIME_DIR and not reset:
            return
        RUNTIME_DIR.mkdir(exist_ok=True)
        for name in ("kb_articles.json", "employees.csv"):
            shutil.copyfile(SOURCE_DIR / name, RUNTIME_DIR / name)
        if reset or not (RUNTIME_DIR / "tickets.csv").exists():
            shutil.copyfile(SOURCE_DIR / "tickets.csv", RUNTIME_DIR / "tickets.csv")
        DATA_DIR = RUNTIME_DIR


def _safe(tool):
    """הופך כל חריגה לא צפויה להודעת שגיאה, כדי שהסוכן לא ייפול."""
    @functools.wraps(tool)
    def wrapper(*args, **kwargs):
        try:
            return tool(*args, **kwargs)
        except FileNotFoundError:
            return {"error": "קובץ נתונים חסר. יש להריץ python data/generate.py"}
        except TypeError:
            _log.exception("%s: bad arguments", tool.__name__)
            return {"error": f"ארגומנטים שגויים או חסרים לכלי {tool.__name__}"}
        except Exception:
            _log.exception("%s failed", tool.__name__)
            return {"error": f"הכלי {tool.__name__} נכשל בגלל תקלה פנימית"}
    return wrapper


def _clean(value) -> str:
    """טקסט בשורה אחת. מודלים שולחים לפעמים מספר במקום מחרוזת, או None."""
    return "" if value is None else " ".join(str(value).split())


def _read_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / name, dtype=str, keep_default_na=False, encoding="utf-8")


def _searchable(text: str) -> str:
    return GENERIC_PHRASES.sub(" ", text)


def _load_articles() -> list[dict]:
    return json.loads((DATA_DIR / "kb_articles.json").read_text(encoding="utf-8"))


def _now(tickets: pd.DataFrame) -> datetime:
    """השעון של הנתונים: מועד הפנייה האחרונה.

    הנתונים סינתטיים וקבועים, ולכן "השעה האחרונה" נמדדת מולם ולא מול שעון המחשב.
    אחרת התקלה הרחבה הייתה נעלמת שעה אחרי יצירת הקבצים.
    """
    if tickets.empty:
        return datetime.now()
    return datetime.strptime(tickets["created_at"].max(), TIME_FORMAT)


def _find_employee(employee_id: str) -> dict | None:
    employees = _read_csv("employees.csv")
    match = employees[employees["employee_id"] == employee_id]
    return None if match.empty else match.iloc[0].to_dict()


@_safe
def search_kb(query: str, top_k: int = 3) -> list[dict] | dict:
    """מחזיר את המאמרים המתאימים ביותר לתיאור התקלה, מהמתאים ביותר, עם score בין 0 ל-1.

    רשימה ריקה פירושה שאין מאמר מתאים.
    """
    query = _clean(query)
    if not query:
        return {"error": "חסר טקסט לחיפוש (query)"}
    try:
        top_k = int(top_k)
    except (TypeError, ValueError):
        return {"error": "top_k חייב להיות מספר שלם"}
    if not 1 <= top_k <= MAX_TOP_K:
        return {"error": f"top_k חייב להיות בין 1 ל-{MAX_TOP_K}"}

    articles = _load_articles()
    # n-grams של תווים מתגברים על תחיליות והטיות בעברית: "המדפסת" מול "מדפסת"
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    # הכותרת נספרת פעמיים, כי היא התיאור המדויק ביותר של התקלה
    matrix = vectorizer.fit_transform(
        _searchable(f"{a['title']} {a['title']} {a['symptoms']}") for a in articles)
    scores = (matrix @ vectorizer.transform([_searchable(query)]).T).toarray().ravel()

    ranked = sorted(range(len(articles)), key=lambda i: (-scores[i], articles[i]["id"]))
    return [{**articles[i], "score": round(float(scores[i]), 3)}
            for i in ranked[:top_k] if scores[i] >= MIN_SCORE]


@_safe
def get_employee(employee_id: str) -> dict:
    """מחזיר את פרטי העובד, הציוד, האחריות והרשאת ה-VPN."""
    employee_id = _clean(employee_id)
    if not employee_id:
        return {"error": "חסר מספר עובד (employee_id)"}
    employee = _find_employee(employee_id)
    if employee is None:
        return {"error": f"עובד {employee_id} לא קיים במערכת"}
    today = _now(_read_csv("tickets.csv")).date().isoformat()
    return {
        **employee,
        "vpn_access": employee["vpn_access"] == "true",
        "warranty_active": employee["warranty_until"] >= today,
    }


@_safe
def get_open_tickets(employee_id: str | None = None, category: str | None = None) -> dict:
    """מחזיר פניות פתוחות, מהחדשה לישנה, לפי עובד ו/או קטגוריה.

    suspected_outages מרכז את החשד לתקלה רחבה בקטגוריה המבוקשת. הוא מחושב על כל
    העובדים, גם כשהסינון הוא לפי עובד אחד.
    """
    employee_id = _clean(employee_id)
    category = _clean(category).lower()
    if category and category not in CATEGORIES:
        return {"error": f"קטגוריה לא מוכרת: {category}. מותר: {', '.join(CATEGORIES)}"}
    if employee_id and _find_employee(employee_id) is None:
        return {"error": f"עובד {employee_id} לא קיים במערכת"}

    tickets = _read_csv("tickets.csv")
    now = _now(tickets)
    selected = tickets[tickets["status"] == "open"]
    if category:
        selected = selected[selected["category"] == category]

    created = pd.to_datetime(selected["created_at"], format=TIME_FORMAT)
    recent = selected[created >= now - OUTAGE_WINDOW]
    outages = [
        {"department": department, "category": cat, "employees_affected": int(count)}
        for (department, cat), count
        in recent.groupby(["department", "category"])["employee_id"].nunique().items()
        if count >= OUTAGE_MIN_EMPLOYEES
    ]

    if employee_id:
        selected = selected[selected["employee_id"] == employee_id]
    selected = selected.sort_values(["created_at", "ticket_id"], ascending=False)
    return {
        "count": len(selected),
        "tickets": selected.to_dict("records"),
        "suspected_outages": outages,
        "as_of": now.strftime(TIME_FORMAT),
    }


@_safe
def create_ticket(employee_id: str, category: str, priority: str, team: str,
                  summary: str, kb_id: str | None = None) -> dict:
    """פותח כרטיס ב-tickets.csv. מפעילים רק אחרי שהנציג אישר במפורש."""
    employee_id, category, priority = _clean(employee_id), _clean(category).lower(), _clean(priority).upper()
    team, summary, kb_id = _clean(team), _clean(summary), _clean(kb_id)

    if category not in CATEGORIES:
        return {"error": f"קטגוריה לא חוקית. מותר: {', '.join(CATEGORIES)}"}
    if priority not in PRIORITIES:
        return {"error": f"עדיפות לא חוקית. מותר: {', '.join(PRIORITIES)}"}
    if team not in TEAMS:
        return {"error": f"צוות לא חוקי. מותר: {', '.join(TEAMS)}"}
    if not summary:
        return {"error": "חסר תיאור קצר של הפנייה (summary)"}
    employee = _find_employee(employee_id)
    if employee is None:
        return {"error": f"עובד {employee_id or '(חסר)'} לא קיים במערכת, ולכן לא נפתח כרטיס"}
    if kb_id and kb_id not in {a["id"] for a in _load_articles()}:
        return {"error": f"מאמר {kb_id} לא קיים במאגר הידע"}

    # הנעילה מונעת משני משתמשים בו-זמנית באפליקציה לקבל אותו מספר כרטיס
    with _write_lock:
        tickets = _read_csv("tickets.csv")
        last = max((int(t.split("-")[1]) for t in tickets["ticket_id"]), default=1000)
        ticket = {
            "ticket_id": f"TCK-{last + 1}",
            "created_at": _now(tickets).strftime(TIME_FORMAT),
            "employee_id": employee_id,
            "department": employee["department"],
            "category": category,
            "priority": priority,
            "team": team,
            "summary": summary,
            "kb_id": kb_id,
            "status": "open",
        }
        with (DATA_DIR / "tickets.csv").open("a", encoding="utf-8", newline="") as f:
            csv.DictWriter(f, fieldnames=TICKET_FIELDS, lineterminator="\n").writerow(ticket)
    return {"ticket_id": ticket["ticket_id"], "status": "created", "ticket": ticket}
