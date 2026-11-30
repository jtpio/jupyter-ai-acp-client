"""
Tests for the notice that tells the user why a turn stopped.
"""

from unittest.mock import MagicMock

import pytest

from jupyter_ai_acp_client.default_acp_client import STOP_REASON_NOTICES

from .test_default_acp_client import SESSION_ID, _make_client_and_persona


class TestStopReasonNotice:
    """
    A turn that ends before the agent completes its answer tells the user why.
    """

    @pytest.mark.parametrize("stop_reason", sorted(STOP_REASON_NOTICES))
    async def test_incomplete_turn_sends_a_notice(self, stop_reason):
        client, conn, persona = _make_client_and_persona()
        conn.prompt.return_value = MagicMock(stop_reason=stop_reason, usage=None)

        await client.prompt_and_reply(session_id=SESSION_ID, prompt="hello")

        persona.send_message.assert_called_once_with(STOP_REASON_NOTICES[stop_reason])

    @pytest.mark.parametrize("stop_reason", ["end_turn", "cancelled"])
    async def test_complete_or_cancelled_turn_sends_no_notice(self, stop_reason):
        client, conn, persona = _make_client_and_persona()
        conn.prompt.return_value = MagicMock(stop_reason=stop_reason, usage=None)

        await client.prompt_and_reply(session_id=SESSION_ID, prompt="hello")

        persona.send_message.assert_not_called()
