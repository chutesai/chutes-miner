from chutes_agent.client import ControlPlaneClient
import pytest
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
from chutes_common.monitoring.models import ClusterState, MonitoringState
from chutes_common.k8s import WatchEvent, WatchEventType
from kubernetes_asyncio.client.exceptions import ApiException

@pytest.fixture(autouse=True)
def setup(
    mock_load_k8s_config, mock_core_client_class, mock_batch_client_class, 
    mock_apps_client_class
):
    pass

def test_resource_monitor_init(
    mock_core_client, mock_batch_client, mock_apps_client
):
    """Test monitor initialization"""
    from chutes_agent.monitor import ResourceMonitor
    monitor = ResourceMonitor()
    assert monitor.control_plane_client is None
    assert monitor.collector is not None
    assert monitor.core_v1 == mock_core_client
    assert monitor.apps_v1 == mock_apps_client
    assert monitor.batch_v1 == mock_batch_client
    assert monitor._watcher_task is None
    assert monitor._status.state == MonitoringState.STOPPED

def test_resource_monitor_status_property(resource_monitor):
    """Test status property access"""
    status = resource_monitor.status
    assert hasattr(status, 'state')
    assert status.state == MonitoringState.STOPPED

@pytest.mark.asyncio
async def test_start_monitoring(resource_monitor):
    """Test starting monitoring"""
    with patch.object(resource_monitor, '_start_monitoring_tasks') as mock_start:
        with patch.object(resource_monitor, '_register_cluster') as mock_register:
            await resource_monitor.start("http://test-control-plane")
            
            # Verify control plane client was set
            assert resource_monitor.control_plane_client is not None
            mock_start.assert_called_once()
            mock_register.assert_called_once

@pytest.mark.asyncio
async def test_auto_start_no_persisted_url_stays_stopped(resource_monitor):
    """With no persisted URL, auto_start is a no-op and starts no recovery loop."""
    with patch.object(resource_monitor, '_load_control_plane_url', return_value=None):
        with patch.object(resource_monitor, '_ensure_recovery_loop') as mock_loop:
            await resource_monitor.auto_start()

    mock_loop.assert_not_called()
    assert resource_monitor._recovery_task is None


@pytest.mark.asyncio
async def test_auto_start_connection_failure_recovers_not_errors(resource_monitor):
    """A failed auto-start must not raise, and must not use the ERROR state.

    Regression: a stale/unreachable persisted control plane URL used to leave the
    monitor in ERROR, which failed the liveness probe and crash-looped the pod.
    It now goes to DEGRADED (probe stays healthy) and retries in the background.
    """
    url = "http://control-plane.example.com"
    with patch.object(resource_monitor, '_load_control_plane_url', return_value=url):
        with patch.object(resource_monitor, '_send_all_resources',
                          side_effect=Exception("Cannot connect to host")):
            with patch.object(resource_monitor, '_ensure_recovery_loop') as mock_loop:
                # Must not raise -- the agent has to stay alive.
                await resource_monitor.auto_start()

    assert resource_monitor.state == MonitoringState.DEGRADED
    assert "Not connected" in resource_monitor.status.error_message
    mock_loop.assert_called_once()


@pytest.mark.asyncio
async def test_start_connection_failure_recovers_and_raises(resource_monitor):
    """An explicit start() that can't connect recovers in the background but still
    surfaces the failure to the caller (DEGRADED, not ERROR)."""
    from chutes_agent.exceptions import InvalidOperationError

    with patch.object(resource_monitor, '_persist_control_plane_url'):
        with patch.object(resource_monitor, '_register_cluster',
                          side_effect=Exception("Cannot connect to host")):
            with patch.object(resource_monitor, '_ensure_recovery_loop') as mock_loop:
                with pytest.raises(InvalidOperationError):
                    await resource_monitor.start("http://control-plane.example.com")

    assert resource_monitor.state == MonitoringState.DEGRADED
    mock_loop.assert_called_once()


@pytest.mark.asyncio
async def test_recovery_loop_stops_when_state_leaves_degraded(resource_monitor):
    """The recovery loop self-terminates once an intentional start/stop moves the
    state out of DEGRADED -- no cancellation required."""
    resource_monitor.state = MonitoringState.RUNNING
    connect = patch.object(resource_monitor, '_try_connect')
    with patch('asyncio.sleep', new=AsyncMock()):
        with connect as mock_connect:
            await resource_monitor._recovery_loop()

    # It observed a non-DEGRADED state and returned without attempting.
    mock_connect.assert_not_called()


@pytest.mark.asyncio
async def test_stop_monitoring(resource_monitor):
    """Test stopping monitoring"""
    # Create a mock task
    async def dummy_task():
        while True:
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                raise
    
    # Start the task and assign it
    mock_task = asyncio.create_task(dummy_task())
    resource_monitor._watcher_task = mock_task
    
    await resource_monitor.stop_monitoring_tasks()
    
    assert mock_task.cancelled()
    assert resource_monitor._watcher_task is None
    assert resource_monitor.state == MonitoringState.STOPPED

@pytest.mark.asyncio
async def test_stop_monitoring_no_task(resource_monitor):
    """Test stopping monitoring when no task exists"""
    resource_monitor._watcher_task = None
    
    # Should not raise exception
    await resource_monitor.stop_monitoring_tasks()
    assert resource_monitor.state == MonitoringState.STOPPED

@pytest.mark.asyncio
async def test_stop_no_active_client(resource_monitor):
    """Test stop() raises InvalidOperationError when control_plane_client is None"""
    from chutes_agent.exceptions import InvalidOperationError
    
    resource_monitor.control_plane_client = None
    resource_monitor.stop_monitoring_tasks = AsyncMock()
    resource_monitor._clear_control_plane_url = MagicMock()
    
    with pytest.raises(InvalidOperationError) as exc_info:
        await resource_monitor.stop()
    
    assert "no active control plane client" in str(exc_info.value).lower()
    resource_monitor.stop_monitoring_tasks.assert_called_once()

def test_restart(resource_monitor):
    """Test restart functionality"""
    with patch('asyncio.create_task') as mock_create_task:
        with patch.object(resource_monitor, '_async_restart'):
            resource_monitor.state = MonitoringState.RUNNING
            resource_monitor._restart()
            
            mock_create_task.assert_called_once()
            # Verify the task was created with the right coroutine
            args, kwargs = mock_create_task.call_args
            assert hasattr(args[0], '__await__')  # Check it's a coroutine

@pytest.mark.asyncio
async def test_async_restart(resource_monitor):
    """Test async restart functionality"""
    # Setup mocks
    resource_monitor.control_plane_client = AsyncMock()
    resource_monitor.collector.collect_all_resources = AsyncMock(return_value={})
    resource_monitor._stop_monitoring_tasks = AsyncMock()
    resource_monitor._start_monitoring_tasks = AsyncMock()
    
    await resource_monitor._async_restart()
    
    # Verify sequence of calls
    resource_monitor._stop_monitoring_tasks.assert_called_once()
    resource_monitor.collector.collect_all_resources.assert_called_once()
    resource_monitor.control_plane_client.set_cluster_resources.assert_called_once()
    resource_monitor._start_monitoring_tasks.assert_called_once()

@pytest.mark.asyncio
async def test_initialize_success(
    mock_load_k8s_config, mock_core_client_class, mock_apps_client_class, 
    mock_batch_client_class, resource_monitor
):
    """Test successful initialization"""
    # Setup mocks
    resource_monitor.control_plane_client = AsyncMock()
    resource_monitor.collector.collect_all_resources = AsyncMock(return_value={
        'pods': [], 'deployments': [], 'services': [], 'nodes': []
    })
    
    mock_load_k8s_config.assert_called_once()
    mock_core_client_class.assert_called_once()
    mock_apps_client_class.assert_called_once()
    mock_batch_client_class.assert_called_once()

@pytest.mark.asyncio
async def test_initialize_failure(mock_load_k8s_config, resource_monitor):
    """Test initialization failure"""
    mock_load_k8s_config.side_effect=Exception("Config error")
    with pytest.raises(Exception, match="Config error"):
        await resource_monitor.initialize()

@pytest.mark.asyncio
async def test_handle_resource_event(resource_monitor):
    """Test handling resource events"""
    # Setup
    resource_monitor.control_plane_client = AsyncMock()
    
    event = WatchEvent(
        type="ADDED",
        object=MagicMock()
    )
    
    await resource_monitor.handle_resource_event(event)
    
    resource_monitor.control_plane_client.send_resource_update.assert_called_once_with(event)

@pytest.mark.asyncio
async def test_handle_resource_event_error(resource_monitor):
    """Test handling resource event with error"""
    # Setup
    resource_monitor.control_plane_client = AsyncMock()
    resource_monitor.control_plane_client.send_resource_update.side_effect = Exception("Network error")
    
    event = WatchEvent(
        type="ADDED",
        object=MagicMock()
    )
    
    # Should not raise exception, just log error
    await resource_monitor.handle_resource_event(event)

@pytest.mark.asyncio
@patch('asyncio.sleep', side_effect=[0, asyncio.CancelledError()])
async def test_send_heartbeat(mock_sleep, resource_monitor):
    """Test sending heartbeat"""
    resource_monitor.control_plane_client = AsyncMock()
    
    await resource_monitor.send_heartbeat()
    
    # Should have sent at least one heartbeat
    assert resource_monitor.control_plane_client.send_heartbeat.call_count >= 1

@pytest.mark.asyncio
@patch('asyncio.sleep', side_effect=[0, asyncio.CancelledError()])
async def test_send_heartbeat_error_handling(mock_sleep, resource_monitor):
    """Test heartbeat error handling"""
    resource_monitor.control_plane_client = AsyncMock()
    resource_monitor.control_plane_client.send_heartbeat.side_effect = Exception("Network error")
    resource_monitor._restart = MagicMock()

    # Should continue despite errors
    await resource_monitor.send_heartbeat()

    resource_monitor._restart.assert_called_once()

@pytest.mark.asyncio
async def test_watch_namespaced_deployments_success(resource_monitor, mock_watch):
    """Test watching deployments successfully"""
    # Setup
    resource_monitor.apps_v1 = AsyncMock()
    resource_monitor.handle_resource_event = AsyncMock()
    
    # Mock watch stream
    
    mock_event = {'type': 'ADDED', 'object': MagicMock()}
    mock_watch.mock_stream_events.append(mock_event)

    with patch('chutes_common.k8s.WatchEvent.from_dict') as mock_from_dict:
        mock_watch_event = MagicMock()
        mock_from_dict.return_value = mock_watch_event
        
        # Cancel after processing one event
        resource_monitor.handle_resource_event.side_effect = asyncio.CancelledError()
        
        await resource_monitor.watch_namespaced_deployments("default")
        
        mock_from_dict.assert_called_once_with(mock_event)
        resource_monitor.handle_resource_event.assert_called_once_with(mock_watch_event)

@pytest.mark.asyncio
async def test_watch_namespaced_deployments_error_triggers_restart(resource_monitor, mock_watch):
    """Test that errors in deployment watching trigger restart"""
    # Setup
    resource_monitor.apps_v1 = AsyncMock()
    resource_monitor._restart = MagicMock()
    
    with patch('kubernetes_asyncio.watch.Watch') as mock_watch:
        # Make stream raise an exception
        mock_watch.return_value.stream.side_effect = Exception("Network error")
        
        # This should trigger restart and break the loop
        await resource_monitor.watch_namespaced_deployments("default")
        
        resource_monitor._restart.assert_called_once()

@pytest.mark.asyncio
async def test_watch_namespaced_pods_success(resource_monitor, mock_watch):
    """Test watching pods successfully"""
    # Setup
    resource_monitor.core_v1 = AsyncMock()
    resource_monitor.handle_resource_event = AsyncMock()
    
    # Mock watch stream
    mock_event = {'type': 'MODIFIED', 'object': MagicMock()}
    mock_watch.mock_stream_events.append(mock_event)
    
    with patch('chutes_common.k8s.WatchEvent.from_dict') as mock_from_dict:
        mock_watch_event = MagicMock()
        mock_from_dict.return_value = mock_watch_event
        
        # Cancel after processing one event
        resource_monitor.handle_resource_event.side_effect = asyncio.CancelledError()
        
        await resource_monitor.watch_namespaced_pods("default")
        
        mock_from_dict.assert_called_once_with(mock_event)
        resource_monitor.handle_resource_event.assert_called_once_with(mock_watch_event)

@pytest.mark.asyncio
async def test_watch_namespaced_pods_error_triggers_restart(resource_monitor):
    """Test that errors in pod watching trigger restart"""
    # Setup
    resource_monitor.core_v1 = AsyncMock()
    resource_monitor._restart = MagicMock()
    
    with patch('kubernetes_asyncio.watch.Watch') as mock_watch:
        # Make stream raise an exception
        mock_watch.return_value.stream.side_effect = Exception("Watch error")
        
        # This should trigger restart and break the loop
        await resource_monitor.watch_namespaced_pods("default")
        
        resource_monitor._restart.assert_called_once()

@pytest.mark.asyncio
async def test_watch_namespaced_services_success(resource_monitor, mock_watch):
    """Test watching services successfully"""
    # Setup
    resource_monitor.core_v1 = AsyncMock()
    resource_monitor.handle_resource_event = AsyncMock()
    
    # Mock watch stream
    mock_event = {'type': 'DELETED', 'object': MagicMock()}
    mock_watch.mock_stream_events.append(mock_event)
    
    with patch('chutes_common.k8s.WatchEvent.from_dict') as mock_from_dict:
        mock_watch_event = MagicMock()
        mock_from_dict.return_value = mock_watch_event
        
        # Cancel after processing one event
        resource_monitor.handle_resource_event.side_effect = asyncio.CancelledError()
        
        await resource_monitor.watch_namespaced_services("default")
        
        mock_from_dict.assert_called_once_with(mock_event)
        resource_monitor.handle_resource_event.assert_called_once_with(mock_watch_event)

@pytest.mark.asyncio
async def test_watch_namespaced_services_error_triggers_restart(resource_monitor):
    """Test that errors in service watching trigger restart"""
    # Setup
    resource_monitor.core_v1 = AsyncMock()
    resource_monitor._restart = MagicMock()
    
    with patch('kubernetes_asyncio.watch.Watch') as mock_watch:
        # Make stream raise an exception
        mock_watch.return_value.stream.side_effect = Exception("Service watch error")
        
        # This should trigger restart and break the loop
        await resource_monitor.watch_namespaced_services("default")
        
        resource_monitor._restart.assert_called_once()

@pytest.mark.asyncio
async def test_start_monitoring_success(resource_monitor):
    """Test successful start monitoring flow"""
    # Setup mocks
    resource_monitor.send_heartbeat = AsyncMock()
    resource_monitor._start_watch_resources = AsyncMock()
    
    await resource_monitor._start_monitoring_tasks()
    
    # Verify state transitions
    assert resource_monitor.state == MonitoringState.RUNNING
    assert resource_monitor.status.error_message is None
    resource_monitor.send_heartbeat.assert_called_once()
    assert resource_monitor._watcher_task is not None
    resource_monitor._start_watch_resources.assert_called_once()

# @pytest.mark.asyncio
# async def test_start_monitoring_failure(resource_monitor):
#     """Test start monitoring failure"""
#     # Setup mocks
#     resource_monitor.send_heartbeat = AsyncMock(side_effect=Exception("Heartbeat failed"))
    
#     with pytest.raises(Exception, match="Heartbeat failed"):
#         await resource_monitor._start_monitoring_tasks()
    
#     # Verify error state
#     assert resource_monitor.state == MonitoringState.ERROR
#     assert resource_monitor.status.error_message == "Heartbeat failed"

@pytest.mark.asyncio
async def test_start_monitoring_cancelled(resource_monitor):
    """Test start monitoring when cancelled"""
    # Setup mocks
    resource_monitor.send_hearbeat = AsyncMock()
    
    # Trigger a cancel for the watcher task
    with patch('asyncio.create_task', side_effect=asyncio.CancelledError()):
        try:
            await resource_monitor._start_monitoring_tasks()
        except asyncio.CancelledError:
            pass   
    
    # Verify state when cancelled
    assert resource_monitor.state == MonitoringState.STOPPED

@pytest.mark.asyncio
@pytest.mark.parametrize('mock_namespaces', [['default', 'kube-system']], indirect=True)
async def test_watch_resources_task_creation(mock_namespaces, resource_monitor):
    """Test that _watch_resources creates correct tasks"""
    # Setup
    resource_monitor.watch_namespaced_deployments = AsyncMock()
    resource_monitor.watch_namespaced_pods = AsyncMock()
    resource_monitor.watch_namespaced_services = AsyncMock()
    resource_monitor.watch_namespaced_jobs = AsyncMock()
    resource_monitor.watch_nodes = AsyncMock()
        
    # Make the gather finish quickly
    with patch('asyncio.gather', side_effect=asyncio.CancelledError()):
        try:
            await resource_monitor._start_watch_resources()
        except asyncio.CancelledError:
            pass
    
    # Verify tasks were created for each namespace
    assert resource_monitor.watch_namespaced_deployments.call_count == 2
    assert resource_monitor.watch_namespaced_pods.call_count == 2
    assert resource_monitor.watch_namespaced_services.call_count == 2
    assert resource_monitor.watch_nodes.call_count == 1

@pytest.mark.asyncio
async def test_watch_resources_exception_handling(resource_monitor):
    """Test exception handling in _watch_resources"""
    # Setup
    resource_monitor.watch_namespaced_deployments = AsyncMock()
    resource_monitor.watch_namespaced_pods = AsyncMock()
    resource_monitor.watch_namespaced_services = AsyncMock()
    resource_monitor.watch_nodes = AsyncMock()
    resource_monitor.send_heartbeat = AsyncMock()
    
    # Mock settings
    with patch('chutes_agent.config.settings') as mock_settings:
        mock_settings.watch_namespaces = ['default']
        
        # Make gather raise an exception
        with patch('asyncio.gather', side_effect=Exception("Gather failed")):
            await resource_monitor._start_watch_resources()
    
    # Verify error state is set
    assert resource_monitor._status.state == MonitoringState.ERROR
    assert resource_monitor._status.error_message == "Gather failed"


# --- Delete event handling tests (no timeout) ---


def _make_deleted_event(obj_type: str, name: str, namespace: str = "default"):
    """Create a WatchEvent for a DELETED resource."""
    obj = MagicMock()
    obj.kind = obj_type
    obj.metadata = MagicMock()
    obj.metadata.name = name
    obj.metadata.namespace = namespace
    return WatchEvent(type=WatchEventType.DELETED, object=obj)


@pytest.mark.asyncio
async def test_check_resource_exists_returns_true_when_resource_exists(resource_monitor):
    """_check_resource_exists returns True when K8s read succeeds."""
    resource_monitor.control_plane_client = AsyncMock()
    event = _make_deleted_event("Pod", "test-pod")
    resource_monitor.core_v1.read_namespaced_pod = AsyncMock()

    result = await resource_monitor._check_resource_exists(event)

    assert result is True
    resource_monitor.core_v1.read_namespaced_pod.assert_called_once_with(
        name="test-pod", namespace="default"
    )


@pytest.mark.asyncio
async def test_check_resource_exists_returns_false_on_404(resource_monitor):
    """_check_resource_exists returns False when resource is gone (404)."""
    resource_monitor.control_plane_client = AsyncMock()
    event = _make_deleted_event("Pod", "test-pod")
    resource_monitor.core_v1.read_namespaced_pod = AsyncMock(
        side_effect=ApiException(status=404)
    )

    result = await resource_monitor._check_resource_exists(event)

    assert result is False


@pytest.mark.asyncio
async def test_check_resource_exists_returns_true_on_other_api_error(resource_monitor):
    """_check_resource_exists assumes resource exists on non-404 ApiException."""
    resource_monitor.control_plane_client = AsyncMock()
    event = _make_deleted_event("Pod", "test-pod")
    resource_monitor.core_v1.read_namespaced_pod = AsyncMock(
        side_effect=ApiException(status=500)
    )

    result = await resource_monitor._check_resource_exists(event)

    assert result is True


@pytest.mark.asyncio
async def test_check_resource_exists_returns_false_for_unknown_resource_type(resource_monitor):
    """_check_resource_exists returns False for unknown resource type."""
    resource_monitor.control_plane_client = AsyncMock()
    event = _make_deleted_event("UnknownKind", "test-unknown")
    event.object.kind = "UnknownKind"

    result = await resource_monitor._check_resource_exists(event)

    assert result is False


@pytest.mark.asyncio
async def test_check_resource_exists_cluster_scoped_resource(resource_monitor):
    """_check_resource_exists uses cluster-scoped read for Node."""
    resource_monitor.control_plane_client = AsyncMock()
    event = _make_deleted_event("Node", "test-node")
    event.object.metadata.namespace = None
    resource_monitor.core_v1.read_node = AsyncMock()

    result = await resource_monitor._check_resource_exists(event)

    assert result is True
    resource_monitor.core_v1.read_node.assert_called_once_with(name="test-node")


@pytest.mark.asyncio
async def test_handle_resource_event_deleted_when_resource_gone_sends_deleted(resource_monitor):
    """When DELETED event received and resource is already gone, send DELETED immediately."""
    resource_monitor.control_plane_client = AsyncMock()
    event = _make_deleted_event("Pod", "test-pod")
    resource_monitor._check_resource_exists = AsyncMock(return_value=False)

    await resource_monitor.handle_resource_event(event)

    resource_monitor.control_plane_client.send_resource_update.assert_called_once_with(event)
    resource_monitor._check_resource_exists.assert_called_once_with(event)


@pytest.mark.asyncio
async def test_handle_resource_event_deleted_when_still_exists_sends_terminating_and_monitors(
    resource_monitor,
):
    """When DELETED event received but resource still exists, send TERMINATING and monitor."""
    resource_monitor.control_plane_client = AsyncMock()
    event = _make_deleted_event("Pod", "test-pod")
    resource_monitor._check_resource_exists = AsyncMock(return_value=True)

    with patch("asyncio.create_task") as mock_create_task:
        await resource_monitor.handle_resource_event(event)

    # Should send TERMINATING event
    call_args = resource_monitor.control_plane_client.send_resource_update.call_args[0][0]
    assert call_args.type == WatchEventType.TERMINATING
    assert call_args.object == event.object

    # Should schedule monitoring task for actual deletion
    mock_create_task.assert_called_once()
    created_coro = mock_create_task.call_args[0][0]
    assert created_coro.cr_code.co_name == "_monitor_resource_actual_deletion"


@pytest.mark.asyncio
async def test_monitor_resource_actual_deletion_sends_deleted_only_when_resource_gone(
    resource_monitor,
):
    """_monitor_resource_actual_deletion sends DELETED only when resource is confirmed gone."""
    resource_monitor.control_plane_client = AsyncMock()
    event = _make_deleted_event("Pod", "test-pod")

    # First call: still exists, second call: gone
    resource_monitor._check_resource_exists = AsyncMock(side_effect=[True, False])
    with patch("asyncio.sleep", AsyncMock()):
        await resource_monitor._monitor_resource_actual_deletion(event)

    # Should have sent exactly one DELETED event
    resource_monitor.control_plane_client.send_resource_update.assert_called_once()
    sent_event = resource_monitor.control_plane_client.send_resource_update.call_args[0][0]
    assert sent_event.type == WatchEventType.DELETED
    assert sent_event.object == event.object


@pytest.mark.asyncio
async def test_monitor_resource_actual_deletion_no_timeout_keeps_waiting(resource_monitor):
    """_monitor_resource_actual_deletion waits indefinitely - no timeout, no premature DELETED."""
    resource_monitor.control_plane_client = AsyncMock()
    event = _make_deleted_event("Pod", "test-pod")

    # Resource stays "existing" for 9 checks, then is gone on 10th - simulates long termination
    check_count = 0

    async def mock_check(_):
        nonlocal check_count
        check_count += 1
        return check_count < 10  # Exists for first 9 checks, gone on 10th

    resource_monitor._check_resource_exists = mock_check
    sleep_calls = []

    async def capture_sleep(seconds):
        sleep_calls.append(seconds)

    with patch("asyncio.sleep", side_effect=capture_sleep):
        await resource_monitor._monitor_resource_actual_deletion(event)

    # Should have slept 9 times (while resource still existed) before sending DELETED
    assert len(sleep_calls) >= 9
    # Should have sent DELETED only once, when resource was finally gone
    resource_monitor.control_plane_client.send_resource_update.assert_called_once()
    sent_event = resource_monitor.control_plane_client.send_resource_update.call_args[0][0]
    assert sent_event.type == WatchEventType.DELETED


@pytest.mark.asyncio
async def test_monitor_resource_actual_deletion_continues_on_exception(resource_monitor):
    """_monitor_resource_actual_deletion continues monitoring after transient errors."""
    resource_monitor.control_plane_client = AsyncMock()
    event = _make_deleted_event("Pod", "test-pod")

    # Raise on first two calls, then return False (resource gone)
    resource_monitor._check_resource_exists = AsyncMock(
        side_effect=[Exception("API blip"), Exception("retry"), False]
    )
    with patch("asyncio.sleep", AsyncMock()):
        await resource_monitor._monitor_resource_actual_deletion(event)

    # Should eventually send DELETED
    resource_monitor.control_plane_client.send_resource_update.assert_called_once()
    sent_event = resource_monitor.control_plane_client.send_resource_update.call_args[0][0]
    assert sent_event.type == WatchEventType.DELETED


@pytest.mark.asyncio
async def test_process_watch_stream_only_advances_resource_version_on_success(resource_monitor):
    """_process_watch_stream must not advance resource_version when handle_resource_event fails."""
    resource_monitor.control_plane_client = AsyncMock()
    ev_fail = {"type": "ADDED", "object": {"kind": "Pod", "metadata": {"name": "p1", "resourceVersion": "10"}}}
    ev_ok = {"type": "ADDED", "object": {"kind": "Pod", "metadata": {"name": "p2", "resourceVersion": "11"}}}

    async def fake_stream():
        yield ev_fail
        yield ev_ok

    mock_stream_ctx = AsyncMock()
    mock_stream_ctx.__aenter__.return_value = fake_stream()
    mock_stream_ctx.__aexit__.return_value = False

    parsed_fail = WatchEvent(
        type=WatchEventType.ADDED,
        object=MagicMock(kind="Pod", metadata=MagicMock(name="p1", resource_version="10")),
    )
    parsed_ok = WatchEvent(
        type=WatchEventType.ADDED,
        object=MagicMock(kind="Pod", metadata=MagicMock(name="p2", resource_version="11")),
    )

    with patch("chutes_agent.monitor.watch.Watch") as mock_watch_cls, patch(
        "chutes_agent.monitor.WatchEvent.from_dict", side_effect=[parsed_fail, parsed_ok]
    ):
        mock_watch_cls.return_value.stream.return_value = mock_stream_ctx

        # If an earlier event fails, a subsequent success must not jump rv past it.
        resource_monitor.handle_resource_event = AsyncMock(side_effect=[False, True])
        rv = await resource_monitor._process_watch_stream(AsyncMock(), "5")
        assert rv == "5"

        # When every event in the stream succeeds, rv advances to the last one.
        mock_watch_cls.return_value.stream.return_value = mock_stream_ctx
        mock_stream_ctx.__aenter__.return_value = fake_stream()
        with patch("chutes_agent.monitor.WatchEvent.from_dict", side_effect=[parsed_fail, parsed_ok]):
            resource_monitor.handle_resource_event = AsyncMock(side_effect=[True, True])
            rv_advanced = await resource_monitor._process_watch_stream(AsyncMock(), "5")
            assert rv_advanced == "11"


async def _single(item):
    yield item


@pytest.mark.asyncio
async def test_handle_resource_event_returns_false_and_logs_exception_type_on_empty_error(
    resource_monitor,
):
    """Empty-message exceptions like TimeoutError log their type name and return False."""
    resource_monitor.control_plane_client = AsyncMock()
    resource_monitor.control_plane_client.send_resource_update.side_effect = asyncio.TimeoutError()
    event = WatchEvent(type=WatchEventType.ADDED, object=MagicMock(kind="Pod"))

    logged = []
    with patch("chutes_agent.monitor.logger.error", side_effect=logged.append):
        ok = await resource_monitor.handle_resource_event(event)

    assert ok is False
    assert any("TimeoutError" in msg for msg in logged)
