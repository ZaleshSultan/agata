"""Execute explicitly joined observations without promoting quoted text to commands."""

import re

from action_router import route_calculation
from .academic_routing import scholarship_request
from .desktop_actions import desktop_action_reply, desktop_tool_for
from .planning import describe, planning_query, select_items
from .registry import Registry
from .scholarship import scholarship_answer
from . import server_monitor


def _read_step(text):
    tool = desktop_tool_for(text)
    if tool in {"desktop_apps", "desktop_windows", "system_metrics"}:
        return "desktop", text
    if server_monitor.requested(text):
        return "debian", None
    study_intent = scholarship_request(text)
    if study_intent:
        return "scholarship", study_intent
    operation, _ = planning_query(text, None)
    if operation:
        return "lifeos_read", operation
    calc = route_calculation(
        re.sub(r"^(?:сколько (?:будет )?|calculate )", "", text, flags=re.I)
    )
    if calc:
        return "calculate", calc.arguments
    return None


async def compound_reply(app, item, *, checkpoint=None):
    text = item["text"].strip()
    if len(text) > 420 or re.search(r"""["'«»“”`\r]""", text):
        return None
    clauses = re.split(
        r"\s*(?:;|\n|,?\s+а (?:потом|затем)\s+|,?\s+и (?:затем )?|\s+and (?:then )?)\s*",
        text,
        flags=re.I,
    )
    if not 2 <= len(clauses) <= 4:
        return None
    steps = [_read_step(clause.strip(" ?,.")) for clause in clauses]
    if not all(steps):
        return None
    if checkpoint:
        checkpoint(True)
    reg = Registry(app, text, {}, {})
    answers = []
    for clause, (kind, args) in zip(clauses, steps):
        if kind == "desktop":
            out = await desktop_action_reply(
                [{**item, "text": args}],
                root=app.state.root,
                observe=app.state.observe_tool,
            )
            answer = out["text"]
        elif kind == "debian":
            status, answer = await server_monitor.inspect()
            app.state.observe_tool("debian_status", status)
        elif kind == "scholarship":
            answer = await scholarship_answer(reg, clause, args)
        else:
            out = await reg.call(kind, args, explicit=True)
            answer = (
                describe(select_items(out, args["operation"], clause))
                if kind == "lifeos_read"
                else str(out.get("data") or out.get("detail"))
            )
        answers.append(answer)
    return {"text": "\n\n".join(answers)}
