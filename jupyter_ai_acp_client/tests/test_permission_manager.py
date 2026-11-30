"""
Tests for the pending permission requests of the ACP client.
"""

import asyncio

import pytest
from acp.schema import PermissionOption

from jupyter_ai_acp_client.permission_manager import PermissionManager

SESSION_ID = "sess-1"
TOOL_CALL_ID = "tc-1"
OPTIONS = [
    PermissionOption(option_id="allow", name="Allow", kind="allow_once"),
    PermissionOption(option_id="reject", name="Reject", kind="reject_once"),
]


def _manager() -> PermissionManager:
    return PermissionManager(asyncio.get_running_loop())


class TestResolve:
    async def test_offered_option_resolves_the_request(self):
        manager = _manager()
        future = manager.create_request(SESSION_ID, TOOL_CALL_ID, options=OPTIONS)

        assert manager.resolve(SESSION_ID, TOOL_CALL_ID, "allow") is True
        assert await future == "allow"

    async def test_option_that_was_not_offered_is_refused(self):
        manager = _manager()
        future = manager.create_request(SESSION_ID, TOOL_CALL_ID, options=OPTIONS)

        with pytest.raises(ValueError):
            manager.resolve(SESSION_ID, TOOL_CALL_ID, "allow_always")

        assert not future.done()

    async def test_unknown_request_returns_false(self):
        manager = _manager()

        assert manager.resolve(SESSION_ID, "missing", "allow") is False


class TestCancelAllPending:
    async def test_pending_requests_of_the_session_resolve_to_none(self):
        manager = _manager()
        future = manager.create_request(SESSION_ID, TOOL_CALL_ID, options=OPTIONS)
        other = manager.create_request("sess-2", TOOL_CALL_ID, options=OPTIONS)

        assert manager.cancel_all_pending(SESSION_ID) == 1
        assert await future is None
        assert not other.done()
