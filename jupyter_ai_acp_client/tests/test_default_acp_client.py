"""Tests for content block building and session management in JaiAcpClient."""

import asyncio
import logging
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from acp.exceptions import RequestError
from acp.schema import (
    AgentMessageChunk,
    AvailableCommand,
    AvailableCommandsUpdate,
    ConfigOptionUpdate,
    CurrentModeUpdate,
    ResourceContentBlock,
    TextContentBlock,
    Usage,
    UsageUpdate,
)

from jupyterlab_chat.models import FileAttachment, NotebookAttachment

from jupyter_ai_persona_manager.persona_events import PersonaSessionState

from jupyter_ai_acp_client.base_acp_persona import BaseAcpPersona
from jupyter_ai_acp_client.default_acp_client import JaiAcpClient
from jupyter_ai_acp_client.tool_call_manager import ToolCallManager


SESSION_ID = "sess-1"


def _state() -> PersonaSessionState:
    """A real PersonaSessionState with no event logger, so its typed properties
    store values in memory without emitting. The report_*/get_* methods
    round-trip through the real state object."""
    return PersonaSessionState(
        event_logger=None,
        chat_id="test-room",
        persona_id="test-persona",
        log=logging.getLogger("test"),
    )


def _make_client_and_persona():
    """Create a minimal mock JaiAcpClient with a persona wired for testing."""
    client = object.__new__(JaiAcpClient)
    client._prompt_locks_by_session = {}
    client._cancel_requested = {}
    client._pending_new_sessions = 0
    client._early_updates = {}
    client._permission_manager = MagicMock()

    # Mock connection
    conn = AsyncMock()
    conn.prompt = AsyncMock(return_value=MagicMock())
    client.get_connection = AsyncMock(return_value=conn)

    # Mock persona
    persona = MagicMock()
    persona.log = MagicMock()
    persona.state = MagicMock()
    persona.chat = MagicMock()
    persona.chat.get_message.return_value = None

    # Mock tool call manager
    client._tool_call_manager = MagicMock()

    client._personas_by_session = {SESSION_ID: persona}

    return client, conn, persona


class TestPromptAndReplyContentBlocks:
    """Tests for how prompt_and_reply builds ACP content blocks."""

    async def test_text_only(self):
        """Without attachments, sends a single TextContentBlock."""
        client, conn, _ = _make_client_and_persona()

        await client.prompt_and_reply(session_id=SESSION_ID, prompt="hello")

        blocks = conn.prompt.call_args.kwargs["prompt"]
        assert len(blocks) == 1
        assert isinstance(blocks[0], TextContentBlock)
        assert blocks[0].text == "hello"

    async def test_file_attachment_produces_resource_block(self):
        """A file attachment produces a ResourceContentBlock with file:// URI."""
        client, conn, _ = _make_client_and_persona()

        await client.prompt_and_reply(
            session_id=SESSION_ID,
            prompt="check this",
            attachments=[FileAttachment(value="src/main.py", mimetype="text/x-python")],
            root_dir="/home/user/notebooks",
        )

        blocks = conn.prompt.call_args.kwargs["prompt"]
        assert len(blocks) == 2
        assert isinstance(blocks[1], ResourceContentBlock)
        assert blocks[1].uri == Path("/home/user/notebooks/src/main.py").resolve().as_uri()
        assert blocks[1].name == "main.py"
        assert blocks[1].mime_type == "text/x-python"

    async def test_notebook_attachment_default_mime_type(self):
        """Notebook attachments get application/x-ipynb+json when mimetype is None."""
        client, conn, _ = _make_client_and_persona()

        await client.prompt_and_reply(
            session_id=SESSION_ID,
            prompt="review",
            attachments=[NotebookAttachment(value="analysis.ipynb")],
            root_dir="/home/user",
        )

        blocks = conn.prompt.call_args.kwargs["prompt"]
        assert blocks[1].mime_type == "application/x-ipynb+json"

    async def test_notebook_explicit_mimetype_preserved(self):
        """When notebook has explicit mimetype, it is preserved."""
        client, conn, _ = _make_client_and_persona()

        await client.prompt_and_reply(
            session_id=SESSION_ID,
            prompt="review",
            attachments=[NotebookAttachment(value="nb.ipynb", mimetype="custom/type")],
            root_dir="/home/user",
        )

        blocks = conn.prompt.call_args.kwargs["prompt"]
        assert blocks[1].mime_type == "custom/type"

    async def test_multiple_attachments_in_order(self):
        """Multiple attachments produce ResourceContentBlocks in order after text."""
        client, conn, _ = _make_client_and_persona()

        await client.prompt_and_reply(
            session_id=SESSION_ID,
            prompt="review all",
            attachments=[
                FileAttachment(value="a.py"),
                NotebookAttachment(value="b.ipynb"),
            ],
            root_dir="/tmp",
        )

        blocks = conn.prompt.call_args.kwargs["prompt"]
        assert len(blocks) == 3
        assert blocks[0].text == "review all"
        assert blocks[1].name == "a.py"
        assert blocks[2].name == "b.ipynb"
        assert blocks[2].mime_type == "application/x-ipynb+json"

    async def test_none_attachments(self):
        """None attachments produces only the text block."""
        client, conn, _ = _make_client_and_persona()

        await client.prompt_and_reply(
            session_id=SESSION_ID,
            prompt="hello",
            attachments=None,
        )

        blocks = conn.prompt.call_args.kwargs["prompt"]
        assert len(blocks) == 1

    async def test_empty_list_attachments(self):
        """Empty attachment list produces only the text block."""
        client, conn, _ = _make_client_and_persona()

        await client.prompt_and_reply(
            session_id=SESSION_ID,
            prompt="hello",
            attachments=[],
        )

        blocks = conn.prompt.call_args.kwargs["prompt"]
        assert len(blocks) == 1

    async def test_empty_value_fallback_name(self):
        """When attachment value is empty, name falls back to '<attachment>'."""
        client, conn, _ = _make_client_and_persona()

        await client.prompt_and_reply(
            session_id=SESSION_ID,
            prompt="check",
            attachments=[FileAttachment(value="")],
        )

        blocks = conn.prompt.call_args.kwargs["prompt"]
        assert blocks[1].name == "<attachment>"

    async def test_mimetype_none_for_file(self):
        """File attachment with no mimetype gets None mime_type."""
        client, conn, _ = _make_client_and_persona()

        await client.prompt_and_reply(
            session_id=SESSION_ID,
            prompt="check",
            attachments=[FileAttachment(value="data.csv")],
            root_dir="/tmp",
        )

        blocks = conn.prompt.call_args.kwargs["prompt"]
        assert blocks[1].mime_type is None

    async def test_no_root_dir_uses_relative_path(self):
        """When root_dir is None, URI is the raw relative path."""
        client, conn, _ = _make_client_and_persona()

        await client.prompt_and_reply(
            session_id=SESSION_ID,
            prompt="check",
            attachments=[FileAttachment(value="subdir/file.py")],
            root_dir=None,
        )

        blocks = conn.prompt.call_args.kwargs["prompt"]
        assert blocks[1].uri == "subdir/file.py"

    async def test_file_uri_format(self):
        """file:// URI has correct RFC 8089 format with three slashes."""
        client, conn, _ = _make_client_and_persona()

        await client.prompt_and_reply(
            session_id=SESSION_ID,
            prompt="check",
            attachments=[FileAttachment(value="test.py")],
            root_dir="/home/user",
        )

        blocks = conn.prompt.call_args.kwargs["prompt"]
        assert blocks[1].uri.startswith("file:///")

    async def test_path_traversal_blocked(self):
        """Attachment path escaping root_dir falls back to raw relative path."""
        client, conn, _ = _make_client_and_persona()

        await client.prompt_and_reply(
            session_id=SESSION_ID,
            prompt="check",
            attachments=[FileAttachment(value="../../../etc/passwd")],
            root_dir="/home/user/notebooks",
        )

        blocks = conn.prompt.call_args.kwargs["prompt"]
        assert blocks[1].uri == "../../../etc/passwd"


def _real_usage_persona():
    """
    A `BaseAcpPersona` created without `__init__` (no subprocess or session),
    carrying the real usage setters and properties so tests cover the actual
    store-then-read round trip. Collaborators the client touches are mocked.
    """

    class _ConcreteAcpPersona(BaseAcpPersona):
        @property
        def defaults(self):  # pragma: no cover - never called in these tests
            return None

    persona = _ConcreteAcpPersona.__new__(_ConcreteAcpPersona)
    persona._acp_context_usage = None
    persona._acp_session_usage = None
    persona.log = logging.getLogger("test")
    # A real state slot so `_sync_awareness_usage` -> `report_usage`
    # round-trips through the real typed properties.
    persona.state = _state()
    persona.chat = MagicMock()
    # `set_status()` (called incidentally by `prompt_and_reply`) builds
    # `as_user()`, which reads `self.defaults`; this persona has none, so mock it.
    persona.as_user = MagicMock()
    return persona


class TestUsageStorage:
    """A usage report received by the client ends up readable on the persona."""

    async def test_usage_update_is_stored_as_context_usage(self):
        client, _, _ = _make_client_and_persona()
        client._loading_sessions = {}
        persona = _real_usage_persona()
        client._personas_by_session[SESSION_ID] = persona
        update = UsageUpdate(sessionUpdate="usage_update", used=41_000, size=200_000)

        await client.session_update(SESSION_ID, update)

        assert persona.acp_context_usage is update

    async def test_prompt_response_usage_is_stored_as_session_usage(self):
        client, conn, _ = _make_client_and_persona()
        persona = _real_usage_persona()
        client._personas_by_session[SESSION_ID] = persona
        usage = Usage(inputTokens=900, outputTokens=340, totalTokens=1_240)
        conn.prompt = AsyncMock(return_value=MagicMock(usage=usage))

        await client.prompt_and_reply(session_id=SESSION_ID, prompt="hello")

        assert persona.acp_session_usage is usage

    async def test_prompt_response_without_usage_stores_nothing(self):
        client, conn, _ = _make_client_and_persona()
        persona = _real_usage_persona()
        client._personas_by_session[SESSION_ID] = persona
        conn.prompt = AsyncMock(return_value=MagicMock(usage=None))

        await client.prompt_and_reply(session_id=SESSION_ID, prompt="hello")

        assert persona.acp_session_usage is None


class TestExtNotification:
    """The generic client is agent-agnostic: every ext notification (including
    vendor `kiro.dev/*` methods, now handled only by KiroAcpClient) is unknown
    to it. Unknown notifications are ignored, unknown requests are rejected as
    JSON-RPC method-not-found."""

    async def test_unknown_ext_notification_is_ignored(self):
        client, _, persona = _make_client_and_persona()

        for method in ("kiro.dev/metadata", "kiro.dev/commands/available", "other.vendor/thing"):
            await client.ext_notification(method, {"sessionId": SESSION_ID})

        persona.report_usage.assert_not_called()
        persona.report_slash_commands.assert_not_called()

    async def test_ext_method_raises_method_not_found(self):
        client, _, _ = _make_client_and_persona()

        with pytest.raises(RequestError) as exc_info:
            await client.ext_method("kiro.dev/metadata", {"sessionId": SESSION_ID})
        assert exc_info.value.code == -32601


class TestAwarenessPush:
    """The client pushes ACP updates onto the persona's awareness API too."""

    async def test_available_commands_update_advertises_over_awareness(self):
        client, _, persona = _make_client_and_persona()
        client._loading_sessions = {}
        persona.report_slash_commands = MagicMock()
        update = AvailableCommandsUpdate(
            sessionUpdate="available_commands_update",
            availableCommands=[
                AvailableCommand(name="compact", description="Compact context"),
                AvailableCommand(name="/clear", description="Clear"),
            ],
        )

        await client.session_update(SESSION_ID, update)

        commands = persona.report_slash_commands.call_args[0][0]
        # Names are leading-slash normalized.
        assert [(c.name, c.description) for c in commands] == [
            ("/compact", "Compact context"),
            ("/clear", "Clear"),
        ]

    async def test_current_mode_update_rebuilds_awareness_config(self):
        client, _, persona = _make_client_and_persona()
        client._loading_sessions = {}
        persona._sync_awareness_config = MagicMock()
        update = CurrentModeUpdate(sessionUpdate="current_mode_update", currentModeId="code")

        await client.session_update(SESSION_ID, update)

        persona.update_acp_current_mode.assert_called_once_with("code")
        persona._sync_awareness_config.assert_called_once()

    async def test_config_option_update_rebuilds_awareness_config(self):
        client, _, persona = _make_client_and_persona()
        client._loading_sessions = {}
        persona._sync_awareness_config = MagicMock()
        update = ConfigOptionUpdate(
            sessionUpdate="config_option_update", configOptions=[]
        )

        await client.session_update(SESSION_ID, update)

        persona.update_acp_config_options.assert_called_once()
        persona._sync_awareness_config.assert_called_once()

    async def test_usage_update_pushes_awareness_usage(self):
        client, _, persona = _make_client_and_persona()
        client._loading_sessions = {}
        persona._sync_awareness_usage = MagicMock()
        update = UsageUpdate(sessionUpdate="usage_update", used=1, size=2)

        await client.session_update(SESSION_ID, update)

        persona.update_acp_context_usage.assert_called_once_with(update)
        persona._sync_awareness_usage.assert_called_once()


class TestLoadSessionCleanup:
    """Tests for _loading_sessions cleanup on failure."""

    async def test_failed_load_session_removes_task_from_loading_sessions(self):
        """A failed load_session cleans up its task so retries can start fresh."""
        client = object.__new__(JaiAcpClient)
        client.event_loop = asyncio.get_running_loop()
        client._loading_sessions = {}
        client._personas_by_session = {}

        persona = MagicMock()
        error = RequestError(-32002, "Resource not found")

        async def _failing_rpc(*args, **kwargs):
            raise error

        client._load_session_rpc = _failing_rpc

        with pytest.raises(RequestError):
            await client.load_session(persona, "stale-session-id")

        assert "stale-session-id" not in client._loading_sessions
        assert "stale-session-id" not in client._personas_by_session


def _loading_client_and_persona():
    """
    A client whose session is in the middle of a `session/load` request.
    """
    client, _, _ = _make_client_and_persona()
    persona = _real_usage_persona()
    client._personas_by_session = {SESSION_ID: persona}
    pending_load = asyncio.get_running_loop().create_future()
    client._loading_sessions = {SESSION_ID: pending_load}
    return client, persona, pending_load


class TestSessionUpdatesDuringLoad:
    """
    During `session/load` the agent replays the conversation and can send
    state updates. The replay is skipped, the state updates are kept.
    """

    async def test_persona_is_registered_while_the_load_is_in_flight(self):
        client = object.__new__(JaiAcpClient)
        client.event_loop = asyncio.get_running_loop()
        client._loading_sessions = {}
        client._personas_by_session = {}
        persona = MagicMock()
        registered_during_load = []

        async def _rpc(*args, **kwargs):
            registered_during_load.append(client._personas_by_session.get(SESSION_ID))
            return MagicMock()

        client._load_session_rpc = _rpc

        await client.load_session(persona, SESSION_ID)

        assert registered_during_load == [persona]

    async def test_available_commands_are_kept(self):
        client, persona, pending_load = _loading_client_and_persona()

        await client.session_update(
            session_id=SESSION_ID,
            update=AvailableCommandsUpdate(
                session_update="available_commands_update",
                available_commands=[AvailableCommand(name="compact", description="Compact")],
            ),
        )
        pending_load.cancel()

        assert [c.name for c in persona.get_slash_commands()] == ["/compact"]

    async def test_context_usage_is_kept(self):
        client, persona, pending_load = _loading_client_and_persona()

        await client.session_update(
            session_id=SESSION_ID,
            update=UsageUpdate(session_update="usage_update", used=1200, size=200000),
        )
        pending_load.cancel()

        assert persona.acp_context_usage.used == 1200

    async def test_replayed_messages_are_skipped(self):
        client, persona, pending_load = _loading_client_and_persona()

        await client.session_update(
            session_id=SESSION_ID,
            update=AgentMessageChunk(
                session_update="agent_message_chunk",
                content=TextContentBlock(type="text", text="old reply"),
            ),
        )
        pending_load.cancel()

        client._tool_call_manager.get_or_create_text_message.assert_not_called()


def _commands_update() -> AvailableCommandsUpdate:
    return AvailableCommandsUpdate(
        session_update="available_commands_update",
        available_commands=[AvailableCommand(name="compact", description="Compact")],
    )


class TestSessionUpdatesBeforeNewSessionResponse:
    """
    An agent can send updates for a new session before its response to
    `session/new`. The client does not know the persona of the session yet.
    """

    def _client(self):
        client, _, _ = _make_client_and_persona()
        client._personas_by_session = {}
        client._loading_sessions = {}
        return client

    async def test_early_update_is_applied_after_the_session_is_registered(self):
        client = self._client()
        persona = _real_usage_persona()

        async def _rpc(*args, **kwargs):
            await client.session_update(session_id="new-1", update=_commands_update())
            return MagicMock(session_id="new-1")

        client._new_session_rpc = _rpc

        await client.create_session(persona)

        assert client._personas_by_session["new-1"] is persona
        assert [c.name for c in persona.get_slash_commands()] == ["/compact"]
        assert client._early_updates == {}

    async def test_update_for_an_unknown_session_is_not_kept(self):
        client = self._client()

        await client.session_update(session_id="unknown", update=_commands_update())

        assert client._early_updates == {}

    async def test_failed_request_discards_the_early_updates(self):
        client = self._client()

        async def _rpc(*args, **kwargs):
            await client.session_update(session_id="new-1", update=_commands_update())
            raise RequestError(-32603, "Internal error")

        client._new_session_rpc = _rpc

        with pytest.raises(RequestError):
            await client.create_session(MagicMock())

        assert client._early_updates == {}
        assert client._pending_new_sessions == 0


class TestWriteTextFileNotebookGuard:
    """write_text_file refuses direct writes to .ipynb files (notebooks must be
    edited via the notebook MCP tools), while other files write normally."""

    async def test_write_to_notebook_is_rejected(self, tmp_path):
        client, _, _ = _make_client_and_persona()
        nb_path = str(tmp_path / "analysis.ipynb")

        with pytest.raises(RequestError) as exc_info:
            await client.write_text_file(
                content='{"cells": []}', path=nb_path, session_id=SESSION_ID
            )

        assert exc_info.value.code == -32602  # invalid_params
        assert "MCP tools" in str(exc_info.value.data)
        # The notebook file must not have been created.
        assert not (tmp_path / "analysis.ipynb").exists()

    async def test_write_to_non_notebook_still_succeeds(self, tmp_path):
        client, _, _ = _make_client_and_persona()
        txt_path = tmp_path / "notes.txt"

        result = await client.write_text_file(
            content="hello", path=str(txt_path), session_id=SESSION_ID
        )

        assert result is not None
        assert txt_path.read_text(encoding="utf-8") == "hello"


class TestLateSessionUpdate:
    """The ACP SDK runs each notification as its own task, so a session_update
    can run after prompt_and_reply has returned (#207). It must not bring the
    typing status back."""

    async def test_late_chunk_does_not_set_status_again(self):
        client, _, persona = _make_client_and_persona()
        client._tool_call_manager = ToolCallManager()
        client._loading_sessions = {}
        persona.id = "persona-id"
        persona.chat.add_message.return_value = "msg-late"

        await client.prompt_and_reply(session_id=SESSION_ID, prompt="hello")
        persona.set_status.reset_mock()

        update = AgentMessageChunk(
            sessionUpdate="agent_message_chunk",
            content=TextContentBlock(type="text", text="final"),
        )
        await client.session_update(SESSION_ID, update)

        persona.set_status.assert_not_called()
        persona.chat.add_message.assert_called_once()
