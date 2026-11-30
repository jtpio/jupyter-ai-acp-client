"""
Rendering of ACP agent plans as chat messages.
"""

from acp.schema import PlanEntry

PLAN_TITLE = "**Plan**"
EMPTY_PLAN_NOTE = "*The agent removed all entries from the plan.*"


def render_plan(entries: list[PlanEntry]) -> str:
    """
    Render an ACP plan as a Markdown checklist. Completed entries are checked
    and the entries in progress are bold.
    """
    if not entries:
        return f"{PLAN_TITLE}\n\n{EMPTY_PLAN_NOTE}"

    lines = [PLAN_TITLE, ""]
    for entry in entries:
        # A list item must stay on one line.
        text = " ".join(entry.content.split())
        checkbox = "[x]" if entry.status == "completed" else "[ ]"
        if entry.status == "in_progress":
            text = f"**{text}**"
        lines.append(f"- {checkbox} {text}")
    return "\n".join(lines)
