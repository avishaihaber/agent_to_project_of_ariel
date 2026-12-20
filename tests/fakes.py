"""מודל מדומה לבדיקות: מחזיר תשובות לפי תסריט, בלי רשת ובלי מפתח API."""

import copy
import itertools
import json
from types import SimpleNamespace

_ids = itertools.count(1)


def call(name, args):
    """קריאת כלי כמו שהספק מחזיר אותה. args יכול להיות dict, או מחרוזת לבדיקת JSON שבור."""
    arguments = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
    return SimpleNamespace(id=f"call_{next(_ids)}", type="function",
                           function=SimpleNamespace(name=name, arguments=arguments))


def reply(*calls, content=None, tokens=None):
    message = SimpleNamespace(content=content, tool_calls=list(calls) or None)
    usage = None if tokens is None else SimpleNamespace(total_tokens=tokens)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


class FakeLLM:
    """מחליף את OpenAI(): כל קריאה מחזירה את הפריט הבא בתסריט, או זורקת אותו אם הוא חריגה."""

    def __init__(self, *script):
        self.script = list(script)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(copy.deepcopy(kwargs))
        item = self.script.pop(0) if self.script else reply(content="סיימתי.")
        if isinstance(item, Exception):
            raise item
        return item


PROPOSAL = dict(employee_id="2041", category="network", priority="P1", team="Network",
                summary="VPN לא מתחבר, חלק מתקלה רחבה בכספים", kb_id="KB-001",
                reason="6 עובדים בכספים דיווחו על VPN בשעה האחרונה, ולכן P1. צעד ראשון לפי KB-001: לנתק ולהתחבר מחדש.")


def vpn_script(proposal=PROPOSAL):
    """הזרימה מהמסמך: עובד 2041 בכספים, VPN לא מתחבר, תקלה רחבה במחלקה."""
    return [
        reply(call("get_employee", {"employee_id": "2041"})),
        reply(call("search_kb", {"query": "VPN לא מתחבר"})),
        reply(call("get_open_tickets", {"employee_id": "2041", "category": "network"})),
        reply(call("create_ticket", proposal), content="תקלה רחבה ב-VPN בכספים. מציע P1 לצוות Network."),
    ]
