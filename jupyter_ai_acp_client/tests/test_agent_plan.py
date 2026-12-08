"""
Tests for the rendering of the ACP agent plan as a chat message.
"""

from acp.schema import AgentPlanUpdate, PlanEntry

from jupyter_ai_acp_client.tool_call_manager import ToolCallManager

from .test_default_acp_client import SESSION_ID, _make_client_and_persona
from .test_tool_call_manager import make_persona


def _plan(*statuses: str) -> AgentPlanUpdate:
    return AgentPlanUpdate(
        session_update="plan",
        entries=[
            PlanEntry(content=f"Step {number}", priority="medium", status=status)
            for number, status in enumerate(statuses, 1)
        ],
    )


class TestAgentPlan:
    async def test_plan_update_adds_a_checklist_message(self):
        client, _, persona = _make_client_and_persona()
        client._loading_sessions = {}
        client._tool_call_manager = ToolCallManager()

        await client.session_update(
            session_id=SESSION_ID,
            update=_plan("completed", "in_progress", "pending"),
        )

        new_message = persona.chat.add_message.call_args[0][0]
        assert new_message.body == (
            "**Plan**\n\n- [x] Step 1\n- [ ] **Step 2**\n- [ ] Step 3"
        )

    def test_next_update_replaces_the_plan_message(self):
        mgr = ToolCallManager()
        persona = make_persona(["plan-msg"])
        mgr.handle_plan(SESSION_ID, _plan("in_progress"), persona)

        mgr.handle_plan(SESSION_ID, _plan("completed"), persona)

        persona.chat.add_message.assert_called_once()
        persona.chat.get_message.assert_called_once_with("plan-msg")
        updated = persona.chat.update_message.call_args[0][0]
        assert updated.body == "**Plan**\n\n- [x] Step 1"

    def test_text_after_the_plan_starts_a_new_message(self):
        mgr = ToolCallManager()
        persona = make_persona(["text-1", "plan-msg", "text-2"])
        mgr.get_or_create_text_message(SESSION_ID, persona)

        mgr.handle_plan(SESSION_ID, _plan("pending"), persona)

        assert mgr.get_or_create_text_message(SESSION_ID, persona) == "text-2"
