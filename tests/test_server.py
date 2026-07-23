"""In-memory client/server tests — the SDK's own sanctioned harness.

No subprocess, no real stdio pipe: `create_connected_server_and_client_session`
wires a ClientSession straight to the FastMCP app.
"""

from collections.abc import AsyncGenerator

import pytest
from mcp.client.session import ClientSession
from mcp.shared.memory import create_connected_server_and_client_session

from mcp_server_syshealth.server import mcp as app

EXPECTED_TOOLS = {
    "get_uptime", "get_cpu", "get_memory", "get_disk", "get_service_status", "get_overview",
}


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def client() -> AsyncGenerator[ClientSession]:
    async with create_connected_server_and_client_session(app, raise_exceptions=False) as session:
        yield session


@pytest.mark.anyio
async def test_all_tools_listed(client: ClientSession):
    tools = {t.name for t in (await client.list_tools()).tools}
    assert tools == EXPECTED_TOOLS


@pytest.mark.anyio
async def test_every_tool_has_description_and_output_schema(client: ClientSession):
    for tool in (await client.list_tools()).tools:
        assert tool.description, f"{tool.name} is missing a description"
        assert tool.outputSchema, f"{tool.name} is missing a structured output schema"


@pytest.mark.anyio
async def test_get_uptime(client: ClientSession):
    result = await client.call_tool("get_uptime", {})
    assert not result.isError
    assert result.structuredContent["uptime_seconds"] > 0
    assert result.structuredContent["uptime_human"]


@pytest.mark.anyio
async def test_get_cpu_sample_window(client: ClientSession):
    result = await client.call_tool("get_cpu", {"sample_seconds": 0.1})
    assert not result.isError
    data = result.structuredContent
    assert 0 <= data["percent"] <= 100
    assert len(data["per_core_percent"]) == data["cores_logical"]


@pytest.mark.anyio
async def test_get_cpu_rejects_out_of_range_sample(client: ClientSession):
    result = await client.call_tool("get_cpu", {"sample_seconds": 60})
    assert result.isError
    assert "between 0.1 and 5.0" in result.content[0].text


@pytest.mark.anyio
async def test_get_memory(client: ClientSession):
    result = await client.call_tool("get_memory", {})
    assert not result.isError
    data = result.structuredContent
    assert data["total_bytes"] > 0
    assert 0 <= data["percent_used"] <= 100


@pytest.mark.anyio
async def test_get_disk_root(client: ClientSession):
    result = await client.call_tool("get_disk", {"path": "/"})
    assert not result.isError
    assert result.structuredContent["total_bytes"] > 0


@pytest.mark.anyio
async def test_get_disk_rejects_relative_path(client: ClientSession):
    result = await client.call_tool("get_disk", {"path": "not/absolute"})
    assert result.isError
    assert "absolute" in result.content[0].text


@pytest.mark.anyio
async def test_get_disk_rejects_missing_path(client: ClientSession):
    result = await client.call_tool("get_disk", {"path": "/no/such/path/exists/here"})
    assert result.isError


@pytest.mark.anyio
async def test_service_status_rejects_shell_metacharacters(client: ClientSession):
    for bad in ("foo; rm -rf /", "a b", "../etc/passwd", "$(reboot)", ""):
        result = await client.call_tool("get_service_status", {"unit": bad})
        assert result.isError, f"unit name {bad!r} should have been rejected"


@pytest.mark.anyio
async def test_get_overview(client: ClientSession):
    result = await client.call_tool("get_overview", {})
    assert not result.isError
    data = result.structuredContent
    assert data["process_count"] > 0
    assert data["uptime"]["uptime_seconds"] > 0
