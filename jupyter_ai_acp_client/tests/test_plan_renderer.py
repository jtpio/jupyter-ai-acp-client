"""
Tests for the rendering of ACP agent plans as chat messages.
"""

from unittest.mock import MagicMock

from acp.schema import AgentPlanUpdate, PlanEntry

from jupyter_ai_acp_client.plan_renderer import (
    EMPTY_PLAN_NOTE,
    PLAN_TITLE,
    render_plan,
)
from jupyter_ai_acp_client.tool_call_manager import ToolCallManager

from .test_default_acp_client import SESSION_ID, _make_client_and_persona


def _entry(content: str, status: str = "pending") -> PlanEntry:
    return PlanEntry(content=content, priority="medium", status=status)


def _plan(*entries: PlanEntry) -> AgentPlanUpdate:
    return AgentPlanUpdate(session_update="plan", entries=list(entries))


def _persona(message_ids: list[str]) -> MagicMock:
    persona = MagicMock()
    persona.id = "persona-id"
    persona.chat.add_message.side_effect = list(message_ids)
    return persona


class TestRenderPlan:
    def test_statuses_map_to_a_checklist(self):
        body = render_plan(
            [
                _entry("Load the dataset", "completed"),
                _entry("Train the model", "in_progress"),
                _entry("Write the report"),
            ]
        )

        assert body == (
            f"{PLAN_TITLE}\n"
            "\n"
            "- [x] Load the dataset\n"
            "- [ ] **Train the model**\n"
            "- [ ] Write the report"
        )

    def test_multiline_entry_stays_one_list_item(self):
        body = render_plan([_entry("Train\nthe  model")])

        assert body.splitlines()[-1] == "- [ ] Train the model"

    def test_empty_plan(self):
        assert render_plan([]) == f"{PLAN_TITLE}\n\n{EMPTY_PLAN_NOTE}"


class TestHandlePlan:
    def test_first_update_creates_the_plan_message(self):
        mgr = ToolCallManager()
        persona = _persona(["plan-msg"])

        mgr.handle_plan(SESSION_ID, _plan(_entry("Load the dataset")), persona)

        new_message = persona.chat.add_message.call_args[0][0]
        assert new_message.body == render_plan([_entry("Load the dataset")])
        assert mgr._sessions[SESSION_ID].plan_message_id == "plan-msg"

    def test_next_update_replaces_the_plan_message(self):
        mgr = ToolCallManager()
        persona = _persona(["plan-msg"])
        mgr.handle_plan(SESSION_ID, _plan(_entry("Load the dataset")), persona)
        done = _plan(_entry("Load the dataset", "completed"))

        mgr.handle_plan(SESSION_ID, done, persona)

        persona.chat.add_message.assert_called_once()
        persona.chat.get_message.assert_called_once_with("plan-msg")
        updated = persona.chat.update_message.call_args[0][0]
        assert updated.body == render_plan(done.entries)

    def test_text_after_the_plan_starts_a_new_message(self):
        mgr = ToolCallManager()
        persona = _persona(["text-1", "plan-msg", "text-2"])
        first_text = mgr.get_or_create_text_message(SESSION_ID, persona)

        mgr.handle_plan(SESSION_ID, _plan(_entry("Load the dataset")), persona)
        next_text = mgr.get_or_create_text_message(SESSION_ID, persona)

        assert (first_text, next_text) == ("text-1", "text-2")

    def test_empty_first_update_creates_no_message(self):
        mgr = ToolCallManager()
        persona = _persona(["plan-msg"])

        mgr.handle_plan(SESSION_ID, _plan(), persona)

        persona.chat.add_message.assert_not_called()

    def test_new_turn_starts_a_new_plan_message(self):
        mgr = ToolCallManager()
        persona = _persona(["plan-1", "plan-2"])
        mgr.handle_plan(SESSION_ID, _plan(_entry("Load the dataset")), persona)

        mgr.reset(SESSION_ID)
        mgr.handle_plan(SESSION_ID, _plan(_entry("Write the report")), persona)

        assert mgr._sessions[SESSION_ID].plan_message_id == "plan-2"


class TestAgentPlan:
    async def test_plan_update_is_rendered(self):
        client, _, persona = _make_client_and_persona()
        client._loading_sessions = {}
        update = AgentPlanUpdate(
            session_update="plan",
            entries=[PlanEntry(content="Load", priority="high", status="pending")],
        )

        await client.session_update(session_id=SESSION_ID, update=update)

        client._tool_call_manager.handle_plan.assert_called_once_with(
            SESSION_ID, update, persona
        )
