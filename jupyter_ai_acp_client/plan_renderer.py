"""
Rendering of ACP agent plans as chat messages.
"""

from acp.schema import PlanEntry


def render_plan(entries: list[PlanEntry]) -> str:
    """
    Render an ACP plan as a Markdown checklist. Completed entries are checked
    and the entries in progress are bold.
    """
    lines = ["**Plan**", ""]
    for entry in entries:
        text = entry.content
        if entry.status == "in_progress":
            text = f"**{text}**"
        checkbox = "[x]" if entry.status == "completed" else "[ ]"
        lines.append(f"- {checkbox} {text}")
    return "\n".join(lines)
