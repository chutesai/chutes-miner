"""A server's ID is derived from the miner hotkey and the server name, and a server is matched
to its kubernetes node by name."""

import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from kubernetes.client import V1Node, V1NodeCondition, V1NodeStatus, V1ObjectMeta

from chutes_miner.api.server import util
from chutes_miner.api.server.util import derive_server_id, servers_without_node

HOTKEY = "5FminerHotkey"


def test_server_id_is_stable_for_a_hotkey_and_name():
    assert derive_server_id(HOTKEY, "node-a") == derive_server_id(HOTKEY, "node-a")


def test_server_id_differs_by_name_and_by_hotkey():
    ids = {
        derive_server_id(HOTKEY, "node-a"),
        derive_server_id(HOTKEY, "node-b"),
        derive_server_id("5FotherHotkey", "node-a"),
    }
    assert len(ids) == 3


def test_server_id_is_a_uuid():
    assert str(uuid.UUID(derive_server_id(HOTKEY, "node-a"))) == derive_server_id(HOTKEY, "node-a")


def _node(uid: str, name: str = "node-a") -> V1Node:
    return V1Node(
        metadata=V1ObjectMeta(uid=uid, name=name, labels={"chutes/tee": "true"}),
        status=V1NodeStatus(
            conditions=[V1NodeCondition(type="Ready", status="True")],
            capacity={"nvidia.com/gpu": "8", "cpu": "64", "memory": "512Gi"},
        ),
    )


@pytest.fixture
def tracked():
    """Run track_server with the database replaced by a recorder."""
    added = []
    session = MagicMock()
    session.add = added.append
    session.commit = AsyncMock()
    session.refresh = AsyncMock()
    context = MagicMock()
    context.__aenter__ = AsyncMock(return_value=session)
    context.__aexit__ = AsyncMock(return_value=False)

    async def run(node):
        with (
            patch.object(util, "get_session", return_value=context),
            patch.object(util, "settings", SimpleNamespace(miner_ss58=HOTKEY)),
        ):
            _, server = await util.track_server("validator", 1.0, node)
        return server

    return run


@pytest.mark.asyncio
async def test_tracked_server_gets_the_derived_id_not_the_node_uid(tracked):
    server = await tracked(_node("uid-of-this-node-object"))

    assert server.server_id == derive_server_id(HOTKEY, "node-a")
    assert server.server_id != "uid-of-this-node-object"
    assert server.name == "node-a"


@pytest.mark.asyncio
async def test_a_new_node_object_with_the_same_name_gives_the_same_server_id(tracked):
    first = await tracked(_node("uid-1"))
    second = await tracked(_node("uid-2"))

    assert first.server_id == second.server_id


def _server(name, server_id):
    return SimpleNamespace(name=name, server_id=server_id)


def test_server_with_a_node_of_the_same_name_is_kept_whatever_its_id():
    servers = [_server("node-a", "an-id-stored-earlier"), _server("node-b", "another-id")]
    nodes = [{"name": "node-a"}, {"name": "node-b"}]

    assert servers_without_node(servers, nodes) == []


def test_server_with_no_node_of_its_name_is_reported():
    gone = _server("node-b", "id-b")
    servers = [_server("node-a", "id-a"), gone]

    assert servers_without_node(servers, [{"name": "node-a"}, {"name": "node-c"}]) == [gone]
