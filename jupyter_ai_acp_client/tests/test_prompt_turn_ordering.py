"""
Integration test: session updates sent before the prompt response are handled
before `prompt_and_reply()` returns.
"""

import asyncio
import sys
from unittest.mock import MagicMock

from jupyter_ai_acp_client.default_acp_client import JaiAcpClient

AGENT_SOURCE = '''
import asyncio

from acp import Agent, InitializeResponse, NewSessionResponse, PromptResponse, run_agent
from acp.schema import AgentMessageChunk, TextContentBlock


class OneChunkAgent(Agent):
    def on_connect(self, conn):
        self._conn = conn

    async def initialize(self, protocol_version, **kwargs):
        return InitializeResponse(protocol_version=protocol_version)

    async def new_session(self, cwd, mcp_servers=None, **kwargs):
        return NewSessionResponse(session_id="session-1")

    async def prompt(self, prompt, session_id, **kwargs):
        await self._conn.session_update(
            session_id=session_id,
            update=AgentMessageChunk(
                session_update="agent_message_chunk",
                content=TextContentBlock(type="text", text="hello"),
            ),
        )
        return PromptResponse(stop_reason="end_turn")


asyncio.run(run_agent(OneChunkAgent()))
'''


async def test_last_chunk_is_handled_before_the_turn_ends(tmp_path):
    """
    The agent sends its only chunk immediately before the prompt response. A
    chunk handled after the turn ends is missed by the end-of-turn steps.
    """
    agent_script = tmp_path / "one_chunk_agent.py"
    agent_script.write_text(AGENT_SOURCE)
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        str(agent_script),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
    )
    try:
        client = JaiAcpClient(
            agent_subprocess=process, event_loop=asyncio.get_running_loop()
        )
        persona = MagicMock()
        persona.get_chat_dir.return_value = str(tmp_path)
        persona.get_mcp_settings.return_value = None
        persona.parent.root_dir = str(tmp_path)
        persona.chat.add_message.return_value = "message-1"
        persona.chat.get_message.return_value = None
        session = await client.create_session(persona)

        for _ in range(10):
            persona.chat.update_message.reset_mock()
            await client.prompt_and_reply(
                session_id=session.session_id, prompt="hi"
            )
            assert persona.chat.update_message.called

        connection = await client.get_connection()
        await connection.close()
    finally:
        process.kill()
        await process.wait()
