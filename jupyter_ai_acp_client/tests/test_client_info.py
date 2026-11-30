"""
Tests for the information that the ACP client sends to the agent.
"""

from unittest.mock import AsyncMock, MagicMock, patch

from jupyter_ai_acp_client import __version__
from jupyter_ai_acp_client.default_acp_client import JaiAcpClient


class TestInitialize:
    async def test_client_info_reports_the_package_version(self):
        client = object.__new__(JaiAcpClient)
        client.agent_subprocess = MagicMock()
        conn = AsyncMock()

        with patch(
            "jupyter_ai_acp_client.default_acp_client.connect_to_agent",
            return_value=conn,
        ):
            await client._init_connection()

        assert conn.initialize.call_args.kwargs["client_info"].version == __version__
