"""Exercise gateway instruction ordering through the real MCP client."""

import asyncio
import functools
import json
from itertools import count
from types import SimpleNamespace
from typing import Final

import httpx2
import pytest

from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager
from tests.unit.proxy.mcp_server.test_mcp_server_manager import (
    _declaring_instructions,
    _discovery_server,
    _DiscoveryClock,
    _DiscoveryUpstream,
    _list_discovery_tools,
    _server_with_tools_list_ttl,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("replace_server", [False, True])
@pytest.mark.parametrize("operation", ["health", "list", "call"])
async def test_inflight_requests_only_populate_instructions_for_the_same_server(
    monkeypatch: pytest.MonkeyPatch, replace_server: bool, operation: str
) -> None:
    from litellm.proxy.mcp_server import operations
    from tests._support.mcp_auth_profiles import ProfileUpstream, plain_server

    entered: Final = asyncio.Event()
    release: Final = asyncio.Event()
    original: Final = plain_server()
    upstream: Final = ProfileUpstream()

    async def respond(request: httpx2.Request) -> httpx2.Response:
        if request.url.host == "plain.example.com":
            entered.set()
            await release.wait()
        response: Final = upstream(request)
        if response.status_code == 200 and response.content:
            payload: Final = response.json()
            if "instructions" in payload["result"]:
                payload["result"]["instructions"] = request.url.host
                return httpx2.Response(200, json=payload)
        return response

    manager: Final = MCPServerManager(upstream_transport=httpx2.MockTransport(respond))
    manager.config_mcp_servers = {"plain": original}
    manager.tool_name_to_mcp_server_name_mapping = {"add": "plain", "plain-add": "plain"}
    monkeypatch.setattr(operations, "global_mcp_server_manager", manager)

    async def request() -> None:
        async with manager.catalog.operation():
            if operation == "health":
                assert (await manager.health_check_server("plain")).status == "healthy"
            elif operation == "list":
                assert (await manager.get_tools_page(original)).tools
            else:
                assert (await manager.call_tool("plain", "add", {})).content

    current: Final = (
        original.model_copy(update={"url": "https://replacement.example.com/mcp"}) if replace_server else original
    )
    pending: Final = asyncio.create_task(request())
    try:
        await asyncio.wait_for(entered.wait(), timeout=3)
        if replace_server:
            manager.config_mcp_servers = {"plain": current}
            manager.invalidate_server_definition_caches("plain")
            await manager.ensure_upstream_initialize_instructions_cached(current)
    finally:
        release.set()
        await pending

    expected: Final = "replacement.example.com" if replace_server else "plain.example.com"
    assert operations._merge_gateway_initialize_instructions([current]) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("writer", ["cached_listing", "new_listing"])
async def test_pending_initialize_distinguishes_restored_and_new_instructions(
    monkeypatch: pytest.MonkeyPatch, writer: str
) -> None:
    from litellm.proxy.mcp_server import operations

    server: Final = _server_with_tools_list_ttl(300)
    upstream: Final = _DiscoveryUpstream()
    entered: Final = asyncio.Event()
    release: Final = asyncio.Event()

    async def respond(request: httpx2.Request) -> httpx2.Response:
        if (
            upstream.initializes == 1
            and not entered.is_set()
            and request.method == "POST"
            and json.loads(request.content).get("method") == "server/discover"
        ):
            entered.set()
            await release.wait()
            return await _declaring_instructions(upstream, lambda _: "fresh")(request)
        return await _declaring_instructions(upstream, lambda _: "old")(request)

    manager: Final = MCPServerManager(
        discovery_clock=_DiscoveryClock(), upstream_transport=httpx2.MockTransport(respond)
    )
    monkeypatch.setattr(operations, "global_mcp_server_manager", manager)
    served: Final = functools.partial(operations._merge_gateway_initialize_instructions, [server])
    await _list_discovery_tools(manager, server=server)
    assert served() == "old"
    manager.clear_initialize_instructions()
    assert served() is None
    pending: Final = asyncio.create_task(manager.ensure_upstream_initialize_instructions_cached(server))
    try:
        await asyncio.wait_for(entered.wait(), 3)
        if writer == "cached_listing":
            await _list_discovery_tools(manager, server=server)
            assert upstream.initializes == 1
        else:
            await _list_discovery_tools(manager, server=server, extra_headers={"Authorization": "later-caller"})
        assert served() == "old"
    finally:
        release.set()
        await pending
    assert served() == ("fresh" if writer == "cached_listing" else "old")


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", ["fresh", "", "   "], ids=["updated", "removed", "whitespace"])
async def test_cached_tools_restore_fallback_without_suppressing_the_next_initialize(
    monkeypatch: pytest.MonkeyPatch, reply: str
) -> None:
    from litellm.proxy.mcp_server import operations

    server: Final = _server_with_tools_list_ttl(300)
    upstream: Final = _DiscoveryUpstream()
    respond: Final = _declaring_instructions(upstream, lambda _: "old" if upstream.initializes == 1 else reply)
    manager: Final = MCPServerManager(
        discovery_clock=_DiscoveryClock(), upstream_transport=httpx2.MockTransport(respond)
    )
    monkeypatch.setattr(operations, "global_mcp_server_manager", manager)
    served: Final = functools.partial(operations._merge_gateway_initialize_instructions, [server])
    await _list_discovery_tools(manager, server=server)
    manager.clear_initialize_instructions()
    await _list_discovery_tools(manager, server=server)
    assert served() == "old"
    assert upstream.initializes == 1

    expected: Final = reply.strip() or None
    await manager.ensure_upstream_initialize_instructions_cached(server)
    assert served() == expected
    await _list_discovery_tools(manager, server=server)
    assert served() == expected
    await manager.ensure_upstream_initialize_instructions_cached(server)
    assert upstream.initializes == 2
    assert served() == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["timeout", "failure", "empty", "cancel"])
async def test_instruction_probe_retries_from_start(monkeypatch: pytest.MonkeyPatch, outcome: str) -> None:
    server: Final = _discovery_server()
    module: Final = "litellm.proxy.mcp_server.mcp_server_manager"

    def set_time(now: float) -> None:
        monkeypatch.setattr(f"{module}.time", SimpleNamespace(monotonic=lambda: now))

    set_time(100.0)
    monkeypatch.setattr(f"{module}.MCP_HEALTH_CHECK_TIMEOUT", 10.0)

    upstream: Final = _DiscoveryUpstream()
    attempts: Final = count()
    entered: Final = asyncio.Event()

    async def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method != "POST":
            return await upstream.respond(request)
        if next(attempts) == 0:
            entered.set()
            set_time(110.0 if outcome == "timeout" else 101.0)
            if outcome == "timeout":
                raise httpx2.ReadTimeout("timeout", request=request)
            if outcome == "failure":
                return httpx2.Response(503)
            if outcome == "cancel":
                await asyncio.Event().wait()
            return await _declaring_instructions(upstream, lambda _: "")(request)
        return await _declaring_instructions(upstream, lambda _: "ready")(request)

    manager: Final = MCPServerManager(upstream_transport=httpx2.MockTransport(respond))
    probe: Final = manager.ensure_upstream_initialize_instructions_cached
    first: Final = asyncio.create_task(probe(server))
    await asyncio.wait_for(entered.wait(), 3)
    if outcome == "cancel":
        first.cancel()
    await asyncio.gather(first, return_exceptions=True)
    if outcome != "timeout":
        set_time(109.99)
        await probe(server)
        assert not manager._upstream_initialize_instructions_by_server_id
    set_time(110.0)
    await probe(server)
    assert manager._upstream_initialize_instructions_by_server_id[server.server_id] == "ready"


@pytest.mark.asyncio
@pytest.mark.parametrize("refresh", ["catalog", "discovery", "definition"])
@pytest.mark.parametrize(
    "order", ["alone", "original_first", "replacement_first", "empty_replacement", "refresh_after_replacement"]
)
async def test_instruction_probe_during_catalog_refresh(
    monkeypatch: pytest.MonkeyPatch, refresh: str, order: str
) -> None:
    from litellm.proxy.mcp_server import operations

    server: Final = _discovery_server()
    entered: Final = [asyncio.Event(), asyncio.Event()]
    release: Final = [asyncio.Event(), asyncio.Event()]
    replacement: Final = "" if order == "empty_replacement" else "replacement"
    upstream: Final = _DiscoveryUpstream()
    sequence: Final = count()

    async def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method != "POST":
            return await upstream.respond(request)
        index: Final = next(sequence)
        entered[index].set()
        await release[index].wait()
        return await _declaring_instructions(upstream, lambda _: "original" if index == 0 else replacement)(request)

    manager: Final = MCPServerManager(upstream_transport=httpx2.MockTransport(respond))
    monkeypatch.setattr(operations, "global_mcp_server_manager", manager)
    probe: Final = manager.ensure_upstream_initialize_instructions_cached
    first: Final = asyncio.create_task(probe(server))
    try:
        await asyncio.wait_for(entered[0].wait(), 3)
        if refresh == "definition":
            manager.invalidate_server_definition_caches(server.server_id)
        elif refresh == "discovery":
            manager.invalidate_discovery_lists(server.server_id)
        else:
            manager.clear_initialize_instructions()

        if order != "alone":
            second: Final = asyncio.create_task(probe(server))
            try:
                await asyncio.wait_for(entered[1].wait(), 3)
                if order == "original_first":
                    release[0].set()
                    await first
                    expected: Final = None if refresh == "definition" else "original"
                    assert operations._merge_gateway_initialize_instructions([server]) == expected
            finally:
                release[1].set()
                await second
            if order == "refresh_after_replacement":
                assert operations._merge_gateway_initialize_instructions([server]) == replacement
                manager.clear_initialize_instructions()
    finally:
        release[0].set()
        await first
    original: Final = None if refresh == "definition" else "original"
    expected_after: Final = None if order == "refresh_after_replacement" else replacement or None
    assert operations._merge_gateway_initialize_instructions([server]) == (
        original if order == "alone" else expected_after
    )
    assert upstream.initializes == (1 if order == "alone" else 2)
