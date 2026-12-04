"""The shared kubeconfig for a server can be refreshed from the database or the server's agent,
and a client whose credentials are no longer accepted has it refreshed and retries once."""

import gc
import json
import ssl
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import urllib3
import yaml
from kubernetes import client
from kubernetes.client.rest import ApiException

from chutes_miner.api.k8s import config as config_module
from chutes_miner.api.k8s.client import (
    ClusterApiClient,
    KubernetesMultiClusterClientManager,
    credentials_rejected,
)
from chutes_miner.api.k8s.config import (
    KubeConfig,
    MultiClusterKubeConfig,
    fetch_kubeconfig_from_agent,
)

NAME = "node-a"


def _kubeconfig_dict(token: str, server: str = "https://10.0.0.1:6443", name: str = NAME) -> dict:
    return {
        "apiVersion": "v1",
        "kind": "Config",
        "clusters": [{"name": name, "cluster": {"server": server}}],
        "users": [{"name": name, "user": {"token": token}}],
        "contexts": [{"name": name, "context": {"cluster": name, "user": name}}],
        "current-context": name,
    }


def _kubeconfig(token: str, **kwargs) -> KubeConfig:
    return KubeConfig.from_dict(_kubeconfig_dict(token, **kwargs))


def _token_in_memory() -> str:
    return MultiClusterKubeConfig().kubeconfig.get_user(NAME).token


@pytest.fixture
def memory():
    """The process-wide kubeconfig, holding node-a with the token 'boot-1'."""
    MultiClusterKubeConfig._instance = None
    with patch.object(MultiClusterKubeConfig, "_load"):
        multi_config = MultiClusterKubeConfig()
        multi_config._kubeconfig = _kubeconfig("boot-1")
        yield multi_config
    MultiClusterKubeConfig._instance = None


@pytest.fixture
def database():
    """Replace the database with one server row; returns it and the session."""
    server = SimpleNamespace(
        name=NAME,
        agent_api="http://10.0.0.1:32000",
        kubeconfig=json.dumps(_kubeconfig_dict("boot-1")),
    )
    session = MagicMock()
    session.execute.return_value.unique.return_value.scalar_one_or_none.side_effect = lambda: (
        state.server
    )

    @contextmanager
    def fake_session():
        yield session

    state = SimpleNamespace(server=server, session=session)
    with patch.object(config_module, "get_sync_session", fake_session):
        yield state


@pytest.fixture
def agent():
    with patch.object(config_module, "fetch_kubeconfig_from_agent") as fetch:
        fetch.return_value = _kubeconfig("boot-2")
        yield fetch


@pytest.fixture
def clock():
    now = SimpleNamespace(value=1000.0)
    with patch.object(config_module.time, "monotonic", lambda: now.value):
        yield now


# -- which errors mean the credentials were not accepted ------------------------------------


def _pool_error(reason) -> urllib3.exceptions.MaxRetryError:
    return urllib3.exceptions.MaxRetryError(pool=None, url="/api", reason=reason)


@pytest.mark.parametrize(
    "exc, expected",
    [
        (ApiException(status=401), True),
        (_pool_error(urllib3.exceptions.SSLError("certificate verify failed")), True),
        (_pool_error(ssl.SSLCertVerificationError("unknown ca")), True),
        (urllib3.exceptions.SSLError("certificate verify failed"), True),
        (ApiException(status=403), False),
        (ApiException(status=404), False),
        (ApiException(status=500), False),
        (_pool_error(urllib3.exceptions.NewConnectionError(None, "refused")), False),
        (_pool_error(urllib3.exceptions.ConnectTimeoutError(None, "/api", "timed out")), False),
        (ConnectionRefusedError(), False),
        (ValueError("unrelated"), False),
    ],
)
def test_credentials_rejected(exc, expected):
    assert credentials_rejected(exc) is expected


# -- refreshing the shared kubeconfig --------------------------------------------------------


def test_refresh_fetches_from_the_agent_and_stores_the_new_kubeconfig(memory, database, agent):
    assert memory.refresh(NAME) is True

    agent.assert_called_once_with("http://10.0.0.1:32000")
    assert _token_in_memory() == "boot-2"
    stored = KubeConfig.from_dict(yaml.safe_load(database.server.kubeconfig))
    assert stored.get_user(NAME).token == "boot-2"
    database.session.commit.assert_called_once()


def test_refresh_uses_a_newer_kubeconfig_already_in_the_database(memory, database, agent):
    database.server.kubeconfig = json.dumps(_kubeconfig_dict("stored-by-another-process"))

    assert memory.refresh(NAME) is True

    agent.assert_not_called()
    assert _token_in_memory() == "stored-by-another-process"
    database.session.commit.assert_not_called()


def test_refresh_reports_no_change_when_the_agent_has_the_same_kubeconfig(memory, database, agent):
    agent.return_value = _kubeconfig("boot-1")

    assert memory.refresh(NAME) is False

    assert _token_in_memory() == "boot-1"
    database.session.commit.assert_not_called()


def test_refresh_ignores_an_agent_reply_without_the_servers_context(memory, database, agent):
    agent.return_value = _kubeconfig("boot-2", name="another-node")

    assert memory.refresh(NAME) is False

    assert _token_in_memory() == "boot-1"
    database.session.commit.assert_not_called()


def test_refresh_without_a_server_row_does_nothing(memory, database, agent):
    database.server = None

    assert memory.refresh(NAME) is False

    agent.assert_not_called()


def test_refresh_without_an_agent_address_does_nothing(memory, database, agent):
    database.server.agent_api = None

    assert memory.refresh(NAME) is False

    agent.assert_not_called()


def test_unreachable_agent_is_not_asked_again_until_the_interval_has_passed(
    memory, database, agent, clock
):
    agent.side_effect = OSError("connection refused")

    assert memory.refresh(NAME) is False
    assert memory.refresh(NAME) is False
    clock.value += 29
    assert memory.refresh(NAME) is False
    assert agent.call_count == 1

    clock.value += 2
    assert memory.refresh(NAME) is False
    assert agent.call_count == 2


def test_interval_doubles_while_refreshes_keep_failing_up_to_the_maximum(
    memory, database, agent, clock
):
    agent.side_effect = OSError("connection refused")
    memory.refresh_max_interval = 100

    waits = []
    for _ in range(4):
        memory.refresh(NAME)
        waits.append(memory._next_refresh[NAME] - clock.value)
        clock.value = memory._next_refresh[NAME]

    assert waits == [30, 60, 100, 100]
    assert agent.call_count == 4


def test_a_successful_refresh_resets_the_interval(memory, database, agent, clock):
    agent.side_effect = OSError("connection refused")
    memory.refresh(NAME)
    clock.value = memory._next_refresh[NAME]
    memory.refresh(NAME)
    clock.value = memory._next_refresh[NAME]

    agent.side_effect = None
    assert memory.refresh(NAME) is True
    assert memory._next_refresh[NAME] - clock.value == 30


def test_one_servers_interval_does_not_hold_back_another(memory, database, agent, clock):
    agent.side_effect = OSError("connection refused")
    memory.refresh(NAME)

    memory.refresh("node-b")

    assert agent.call_count == 2


# -- fetching from the agent -----------------------------------------------------------------


def test_fetch_from_agent_signs_the_request_and_parses_the_kubeconfig():
    reply = MagicMock()
    reply.__enter__.return_value.read.return_value = json.dumps(
        {"kubeconfig": yaml.safe_dump(_kubeconfig_dict("boot-2"))}
    ).encode()
    with (
        patch.object(
            config_module, "sign_request", return_value=({"X-Signed": "yes"}, None)
        ) as sign,
        patch.object(config_module.urllib.request, "urlopen", return_value=reply) as urlopen,
    ):
        fetched = fetch_kubeconfig_from_agent("http://10.0.0.1:32000/")

    sign.assert_called_once_with(purpose="registration", management=True)
    request = urlopen.call_args.args[0]
    assert request.full_url == "http://10.0.0.1:32000/config/kubeconfig"
    assert request.get_header("X-signed") == "yes"
    assert urlopen.call_args.kwargs["timeout"] == config_module.AGENT_TIMEOUT_SECONDS
    assert fetched.get_user(NAME).token == "boot-2"


@pytest.mark.asyncio
async def test_adding_a_server_fetches_its_kubeconfig_the_same_way():
    from chutes_miner.api.server import util

    with patch.object(util, "fetch_kubeconfig_from_agent") as fetch:
        fetch.return_value = _kubeconfig("boot-1")
        fetched = await util.get_server_kubeconfig("http://10.0.0.1:32000")

    fetch.assert_called_once_with("http://10.0.0.1:32000")
    assert fetched.get_user(NAME).token == "boot-1"


@pytest.mark.asyncio
async def test_adding_a_server_reports_an_agent_that_cannot_be_reached():
    from chutes_miner.api.server import util

    with patch.object(util, "fetch_kubeconfig_from_agent", side_effect=OSError("refused")):
        with pytest.raises(RuntimeError, match="Failed to retrieve kubeconfig from http://agent"):
            await util.get_server_kubeconfig("http://agent")


# -- the client ------------------------------------------------------------------------------


@pytest.fixture
def api_calls():
    """Replace the request itself; each call records the token the client held at that time."""
    outcomes = []
    tokens = []

    def call_api(self, *args, **kwargs):
        tokens.append(self.configuration.api_key.get("authorization"))
        outcome = outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    with patch.object(client.ApiClient, "call_api", call_api):
        yield SimpleNamespace(outcomes=outcomes, tokens=tokens)


@pytest.fixture
def shared_refresher():
    """Replace MultiClusterKubeConfig.refresh; the tests decide what a refresh finds."""
    with patch.object(MultiClusterKubeConfig, "refresh") as refresh:
        yield SimpleNamespace(refresh=refresh)


def _load_into_memory(token):
    def _refresh(_context):
        MultiClusterKubeConfig().add_config(_kubeconfig(token))
        return True

    return _refresh


def test_rejected_credentials_are_refreshed_and_the_request_is_retried_once(
    memory, api_calls, shared_refresher
):
    api_client = ClusterApiClient(NAME, timeout=7)
    api_calls.outcomes[:] = [ApiException(status=401), "ok"]
    shared_refresher.refresh.side_effect = _load_into_memory("boot-2")

    assert api_client.call_api("/api/v1/nodes", "GET") == "ok"

    shared_refresher.refresh.assert_called_once_with(NAME)
    assert api_calls.tokens == ["Bearer boot-1", "Bearer boot-2"]
    assert api_client.configuration.timeout == 7


def test_a_certificate_failure_is_handled_like_rejected_credentials(
    memory, api_calls, shared_refresher
):
    api_client = ClusterApiClient(NAME)
    api_calls.outcomes[:] = [_pool_error(urllib3.exceptions.SSLError("verify failed")), "ok"]
    shared_refresher.refresh.side_effect = _load_into_memory("boot-2")

    assert api_client.call_api("/api/v1/nodes", "GET") == "ok"
    assert api_calls.tokens == ["Bearer boot-1", "Bearer boot-2"]


def test_the_retry_is_not_retried_again(memory, api_calls, shared_refresher):
    api_client = ClusterApiClient(NAME)
    api_calls.outcomes[:] = [ApiException(status=401), ApiException(status=401), "never"]
    shared_refresher.refresh.side_effect = _load_into_memory("boot-2")

    with pytest.raises(ApiException):
        api_client.call_api("/api/v1/nodes", "GET")

    assert len(api_calls.tokens) == 2
    shared_refresher.refresh.assert_called_once()


def test_the_error_is_raised_when_the_retry_fails_too(memory, api_calls, shared_refresher):
    api_client = ClusterApiClient(NAME)
    api_calls.outcomes[:] = [ApiException(status=401), ApiException(status=401), "never"]
    shared_refresher.refresh.return_value = False

    with pytest.raises(ApiException) as raised:
        api_client.call_api("/api/v1/nodes", "GET")

    assert raised.value.status == 401
    assert len(api_calls.tokens) == 2
    shared_refresher.refresh.assert_called_once_with(NAME)


@pytest.mark.parametrize(
    "error",
    [
        ApiException(status=500),
        ApiException(status=404),
        _pool_error(urllib3.exceptions.NewConnectionError(None, "refused")),
    ],
)
def test_other_errors_are_raised_without_a_refresh(memory, api_calls, shared_refresher, error):
    api_client = ClusterApiClient(NAME)
    api_calls.outcomes[:] = [error, "never"]

    with pytest.raises(type(error)):
        api_client.call_api("/api/v1/nodes", "GET")

    shared_refresher.refresh.assert_not_called()
    assert len(api_calls.tokens) == 1


def test_a_client_reloads_when_the_shared_kubeconfig_for_its_server_is_replaced(
    memory, api_calls, shared_refresher
):
    api_client = ClusterApiClient(NAME)
    # The server was removed and added again at another address.
    memory.remove_config(NAME)
    memory.add_config(_kubeconfig("boot-2", server="https://10.0.0.9:6443"))
    api_calls.outcomes[:] = ["ok"]

    assert api_client.call_api("/api/v1/nodes", "GET") == "ok"

    shared_refresher.refresh.assert_not_called()
    assert api_calls.tokens == ["Bearer boot-2"]
    assert api_client.configuration.host == "https://10.0.0.9:6443"


def test_a_client_is_not_reloaded_when_the_same_kubeconfig_is_added_again(memory):
    api_client = ClusterApiClient(NAME)
    rest_client = api_client.rest_client

    memory.add_config(_kubeconfig("boot-1"))

    assert api_client.rest_client is rest_client


def test_a_client_is_not_reloaded_for_another_servers_kubeconfig(memory):
    api_client = ClusterApiClient(NAME)
    rest_client = api_client.rest_client

    memory.add_config(_kubeconfig("other", name="node-b"))

    assert api_client.rest_client is rest_client


def test_every_client_for_the_server_is_reloaded(memory):
    first, second = ClusterApiClient(NAME, timeout=5), ClusterApiClient(NAME, timeout=30)

    memory.add_config(_kubeconfig("boot-2"))

    assert first.configuration.api_key["authorization"] == "Bearer boot-2"
    assert second.configuration.api_key["authorization"] == "Bearer boot-2"
    assert (first.configuration.timeout, second.configuration.timeout) == (5, 30)


def test_a_client_keeps_what_it_has_when_its_server_is_removed(memory, api_calls):
    api_client = ClusterApiClient(NAME)
    memory.remove_config(NAME)
    api_calls.outcomes[:] = ["ok"]

    assert api_client.call_api("/api/v1/nodes", "GET") == "ok"
    assert api_calls.tokens == ["Bearer boot-1"]


def test_clients_that_are_no_longer_used_are_not_kept_alive_by_their_callback(memory):
    api_client = ClusterApiClient(NAME)
    api_client.close()
    del api_client
    gc.collect()

    memory.add_config(_kubeconfig("boot-2"))

    assert memory._context_update_callbacks[NAME] == []


def test_a_plain_function_can_be_called_on_a_context_update(memory):
    calls = []
    memory.on_context_update(NAME, lambda: calls.append("changed"))

    memory.add_config(_kubeconfig("boot-1"))
    memory.add_config(_kubeconfig("boot-2"))
    memory.add_config(_kubeconfig("other", name="node-b"))

    assert calls == ["changed"]


def test_a_request_that_failed_while_the_client_was_being_reloaded_succeeds_on_the_retry(
    memory, api_calls, shared_refresher
):
    api_client = ClusterApiClient(NAME)

    def reloaded_meanwhile(self, *args, **kwargs):
        if not api_calls.tokens:
            api_calls.tokens.append("first")
            memory.add_config(_kubeconfig("boot-2"))
            raise ApiException(status=401)
        api_calls.tokens.append(self.configuration.api_key["authorization"])
        return "ok"

    # Another thread refreshed first, so this one's refresh finds nothing new.
    shared_refresher.refresh.return_value = False
    with patch.object(client.ApiClient, "call_api", reloaded_meanwhile):
        assert api_client.call_api("/api/v1/nodes", "GET") == "ok"

    assert api_calls.tokens == ["first", "Bearer boot-2"]


def test_api_objects_built_on_the_client_see_the_refreshed_credentials(
    memory, api_calls, shared_refresher
):
    api_client = ClusterApiClient(NAME)
    core = client.CoreV1Api(api_client)
    api_calls.outcomes[:] = [ApiException(status=401), "ok"]
    shared_refresher.refresh.side_effect = _load_into_memory("boot-2")

    api_client.call_api("/api/v1/nodes", "GET")

    assert core.api_client.configuration.api_key["authorization"] == "Bearer boot-2"


def test_an_asynchronous_request_is_refreshed_and_retried_too(memory, api_calls, shared_refresher):
    api_client = ClusterApiClient(NAME)
    api_calls.outcomes[:] = [ApiException(status=401), "ok"]
    shared_refresher.refresh.side_effect = _load_into_memory("boot-2")

    pending = api_client.call_api("/api/v1/nodes", "GET", async_req=True)

    assert pending.get(timeout=10) == "ok"
    shared_refresher.refresh.assert_called_once_with(NAME)
    assert api_calls.tokens == ["Bearer boot-1", "Bearer boot-2"]


def test_an_asynchronous_request_raises_other_errors_from_its_result(
    memory, api_calls, shared_refresher
):
    api_client = ClusterApiClient(NAME)
    api_calls.outcomes[:] = [ApiException(status=500)]

    pending = api_client.call_api("/api/v1/nodes", "GET", async_req=True)

    with pytest.raises(ApiException):
        pending.get(timeout=10)
    shared_refresher.refresh.assert_not_called()


# -- the client manager ----------------------------------------------------------------------


def test_every_client_from_the_manager_is_a_cluster_api_client(memory):
    manager = KubernetesMultiClusterClientManager()
    manager._get_client_for_context.cache_clear()

    tracked = manager._get_client_for_context(NAME, timeout=5)
    explicit = manager._get_client_for_context(NAME, _kubeconfig("being-added"), 5)

    assert isinstance(tracked, ClusterApiClient)
    assert tracked.configuration.timeout == 5
    assert tracked.configuration.api_key["authorization"] == "Bearer boot-1"
    assert isinstance(explicit, ClusterApiClient)
    assert explicit.configuration.api_key["authorization"] == "Bearer being-added"


def test_a_client_started_from_an_explicit_kubeconfig_follows_the_shared_one_once_tracked(
    memory, api_calls, shared_refresher
):
    api_client = ClusterApiClient(NAME, kubeconfig=_kubeconfig("being-added"))
    assert api_client.configuration.api_key["authorization"] == "Bearer being-added"

    memory.add_config(_kubeconfig("tracked"))

    assert api_client.configuration.api_key["authorization"] == "Bearer tracked"


def test_a_server_that_is_not_tracked_yet_gets_the_error_after_one_retry(
    api_calls, shared_refresher
):
    MultiClusterKubeConfig._instance = None
    with patch.object(MultiClusterKubeConfig, "_load"):
        MultiClusterKubeConfig()._kubeconfig = KubeConfig()
        api_client = ClusterApiClient(NAME, kubeconfig=_kubeconfig("being-added"))
        api_calls.outcomes[:] = [ApiException(status=401), ApiException(status=401)]
        shared_refresher.refresh.return_value = False

        with pytest.raises(ApiException):
            api_client.call_api("/api/v1/nodes", "GET")
    MultiClusterKubeConfig._instance = None

    shared_refresher.refresh.assert_called_once_with(NAME)
    assert api_calls.tokens == ["Bearer being-added", "Bearer being-added"]
