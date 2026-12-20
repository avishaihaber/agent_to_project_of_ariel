# סוכן AI לטריאז' פניות IT

סוכן שעוזר לנציג/ת helpdesk בדרג הראשון להחליט מה עושים עם פנייה ולמי להעביר אותה. הנציג מזין מספר עובד ותיאור חופשי. הסוכן בודק את פרטי העובד, את מאגר הידע ואת הפניות הפתוחות, ומציע קטגוריה, עדיפות וצוות עם נימוק. כרטיס נפתח רק אחרי שהנציג מאשר.

פרויקט גמר בקורס Vibe Coding. חברי הקבוצה: אבישי הברמן, בנימין בראונר, שלומי בדיחי.

## מצב הפרויקט

| רכיב | קבצים | מצב |
|---|---|---|
| נתונים, כלים ובדיקות | `data/`, `tools/`, `tests/` | מוכן |
| לולאת הסוכן | `agent/` | נבנתה ונבדקה עם מודל מדומה. הורצה לראשונה מול מודל אמיתי, והממצאים ב-`docs/prompt_injection.md` |
| הערכה | `eval/` | מערך מתויג מוכן: 39 פניות ב-`eval/dataset.json`, נבדק מול הנתונים ב-`tests/test_dataset.py`. סקריפט ההרצה בפיתוח |
| ממשק, דמו חי ועמוד נחיתה | `app.py` | בפיתוח |

## התקנה

נדרש Python 3.10 ומעלה.

```bash
git clone https://github.com/avishaihaber/agent_to_project_of_ariel.git
cd agent_to_project_of_ariel
python -m venv .venv
```

הפעלת הסביבה: ב-Windows `.venv\Scripts\activate`, וב-macOS או Linux `source .venv/bin/activate`. לאחר מכן:

```bash
pip install -r requirements.txt
python -m pytest
```

## משתני סביבה

מעתיקים את `.env.example` לקובץ בשם `.env` וממלאים ערכים. `.env` נמצא ב-`.gitignore` ואסור להעלות אותו. בדמו החי הערכים נשמרים ב-Secrets של הפלטפורמה.

| משתנה | תיאור |
|---|---|
| `LLM_PROVIDER` | ספק המודל, למשל `groq` או `openrouter` |
| `LLM_MODEL` | שם המודל אצל הספק |
| `LLM_API_KEY` | מפתח ה-API |

הנתונים, הכלים והבדיקות עובדים בלי מפתח.

## הכלים

הכלים נמצאים ב-`tools/it_tools.py`. כולם דטרמיניסטיים, ובכל בעיה מחזירים `{"error": "<הסבר>"}` ולא נופלים.

| כלי | מקבל | מחזיר |
|---|---|---|
| `search_kb` | `query`, `top_k=3` | רשימת מאמרים עם `score`. רשימה ריקה אם אין התאמה |
| `get_employee` | `employee_id` | פרטי העובד, `vpn_access` ו-`warranty_active` |
| `get_open_tickets` | `employee_id?`, `category?` | `count`, `tickets`, `suspected_outages`, `as_of` |
| `create_ticket` | `employee_id`, `category`, `priority`, `team`, `summary`, `kb_id?` | `ticket_id`, `status`, `ticket` |

- **תקלה רחבה:** `suspected_outages` כולל מחלקה כשלפחות 5 עובדים שונים ממנה פתחו פנייה באותה קטגוריה בתוך שעה. החישוב נעשה בכלי, לא במודל.
- **אישור אנושי:** `create_ticket` לא יודע אם הנציג אישר. מי שמפעיל אותו חייב לעשות זאת רק אחרי לחיצה על אישור.

## הסוכן

הלולאה נמצאת ב-`agent/core.py`, והפרומפט ב-`agent/prompts.py`. כשהמודל מבקש `create_ticket`, הקוד לא מריץ אותו: הלולאה נעצרת ומחזירה הצעה, והכרטיס נכתב רק כשהממשק קורא ל-`decide(approved=True)`.

```python
from agent.core import Conversation, ConfigError, load_config, make_client

config = load_config()  # ConfigError עם הודעה בעברית אם חסר משתנה
conversation = Conversation(make_client(config), config.model)  # אחת לכל שיחה, ב-st.session_state

result = conversation.ask("ה-VPN לא מתחבר מהבוקר", employee_id="2041")
if result.status == "pending_confirmation":
    # result.proposal: השדות לכרטיס העריכה. result.trace: כל קריאות הכלים והתוצאות שלהן
    result = conversation.decide(approved=True, edits={"priority": "P2"})  # או approved=False
```

| `status` | מה מציגים |
|---|---|
| `answer` | תשובה או שאלת הבהרה ב-`text` |
| `pending_confirmation` | כרטיס עריכה מ-`proposal`, עם כפתורי אישור ודחייה |
| `created` | הכרטיס שנפתח ב-`ticket` |
| `cancelled` | ההצעה נדחתה ולא נפתח כרטיס |
| `rate_limited`, `error`, `max_steps` | ההודעה ב-`text`, כבר בעברית |

הרצה על פנייה אחת מהשורה, בלי לפתוח כרטיס: `python -m agent.core 2041 "ה-VPN לא מתחבר מהבוקר"`.

## הנתונים

כל הנתונים סינתטיים, ואין בהם מידע על אנשים או על חברה אמיתיים. הם נוצרים ב-`data/generate.py` עם `seed=42`:

| קובץ | תוכן |
|---|---|
| `kb_articles.json` | 40 מאמרי ידע, 8 בכל קטגוריה |
| `employees.csv` | 64 עובדים ב-8 מחלקות |
| `tickets.csv` | 26 פניות, מתוכן 4 סגורות |

מקרים שהוכנסו בכוונה: תקלת VPN רחבה במחלקת הכספים (6 פניות בשעה האחרונה, שכל אחת סווגה לבדה כ-P2), פנייה כפולה של עובד 2010, עובדים בלי הרשאת VPN, ואחריות שפגה.

- **הזמן בנתונים קבוע:** "עכשיו" הוא מועד הפנייה האחרונה (17.12.2026 בשעה 10:00), ולא שעון המחשב. אחרת התקלה הרחבה הייתה נעלמת אחרי שעה.
- **עותק עבודה:** האפליקציה קוראת ל-`it_tools.use_working_copy()` בתחילת הריצה. מאותו רגע הכלים עובדים מול `.runtime/`, שלא נכנסת ל-git, ו-`data/tickets.csv` לא משתנה. `use_working_copy(reset=True)` מחזיר את התור למצב המקורי.
- **בלי עותק עבודה**, פתיחת כרטיס מוסיפה שורה ל-`data/tickets.csv`. `python data/generate.py` מאפס את הקובץ.

## עבודה ב-git

אין commit ישיר ל-`main`. כל שינוי נעשה ב-branch ונכנס דרך Pull Request שחבר קבוצה אחר סוקר ומאשר. הנחיות לכלי ה-AI נמצאות ב-[CLAUDE.md](CLAUDE.md).
