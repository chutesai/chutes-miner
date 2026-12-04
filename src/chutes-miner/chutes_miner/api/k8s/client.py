import ssl
import threading
from functools import lru_cache
from typing import Optional
from chutes_miner.api.k8s.config import KubeConfig, MultiClusterKubeConfig
from chutes_miner.api.k8s.exceptions import KubeContextNotFound, KubeconfigNotFound
import urllib3
from kubernetes import client, config
from kubernetes.client.rest import ApiException, RESTClientObject
from loguru import logger


def credentials_rejected(exc: BaseException) -> bool:
    """
    True when a request failed because the cluster did not accept the client's credentials or
    the client did not accept the cluster's certificate. A server that cannot be reached at all
    is not one of these.
    """
    if isinstance(exc, ApiException):
        return exc.status == 401
    if isinstance(exc, urllib3.exceptions.MaxRetryError):
        return isinstance(exc.reason, (urllib3.exceptions.SSLError, ssl.SSLError))
    return isinstance(exc, (urllib3.exceptions.SSLError, ssl.SSLError))


class ClusterApiClient(client.ApiClient):
    """
    The ApiClient used for every server's cluster.

    It registers with the shared MultiClusterKubeConfig and reloads itself whenever the
    kubeconfig for its server is replaced there. When its credentials are not accepted, it has
    the shared kubeconfig refreshed, which reloads it if there is a newer one, and retries the
    request once. Every other error is raised as is.

    A client may start from an explicit kubeconfig (a server being added, before it is
    tracked); anything it reloads later comes from the shared kubeconfig.
    """

    def __init__(
        self,
        context_name: str,
        kubeconfig: Optional[KubeConfig] = None,
        timeout: Optional[int] = None,
    ):
        self.context_name = context_name
        self._timeout = timeout
        self._lock = threading.Lock()
        super().__init__(configuration=self._load_configuration(kubeconfig))
        MultiClusterKubeConfig().on_context_update(context_name, self.reload)

    def _load_configuration(self, kubeconfig: Optional[KubeConfig] = None) -> client.Configuration:
        configuration = client.Configuration()
        config.kube_config.load_kube_config_from_dict(
            (kubeconfig or MultiClusterKubeConfig().kubeconfig).to_dict(),
            context=self.context_name,
            client_configuration=configuration,
            persist_config=False,
        )
        configuration.timeout = self._timeout
        return configuration

    def reload(self) -> None:
        """Connect with the kubeconfig the shared MultiClusterKubeConfig now holds for this server."""
        with self._lock:
            # The base class reads its kubeconfig once, when it is built, and sets up its
            # connections from it; these are those two steps again.
            self.configuration = self._load_configuration()
            self.rest_client = RESTClientObject(self.configuration)
        logger.info(f"Reloaded client for {self.context_name} from the shared kubeconfig")

    def call_api(self, *args, **kwargs):
        if kwargs.get("async_req"):
            # The underlying client would hand the bare request to its thread pool, where a
            # failure only surfaces from the result. Run this method there instead, so an
            # asynchronous request gets the same refresh and retry.
            return self.pool.apply_async(self.call_api, args, {**kwargs, "async_req": False})
        try:
            return super().call_api(*args, **kwargs)
        except Exception as exc:
            if not credentials_rejected(exc):
                raise
            logger.warning(
                f"Credentials for {self.context_name} were not accepted ({type(exc).__name__}); "
                "refreshing its kubeconfig and retrying once"
            )
        # A refresh that finds a newer kubeconfig updates the shared one, which reloads this
        # client. If there is nothing newer, the retry fails the same way and that is raised.
        MultiClusterKubeConfig().refresh(self.context_name)
        return super().call_api(*args, **kwargs)


class KubernetesMultiClusterClientManager:
    def __init__(self, default_timeout: int = 30):
        """
        Args:
            default_timeout: Default timeout in seconds for API calls (default: 10)
        """
        self.multi_config = MultiClusterKubeConfig()
        self.default_timeout = default_timeout

    def get_api_client(self, context_name, timeout: Optional[int] = None) -> client.ApiClient:
        _client = None
        try:
            _client = self._get_client_for_context(context_name, timeout=timeout)
        except KubeContextNotFound as e:
            logger.error(f"Failed to get api client:\n{e}")

        return _client

    def get_app_client(self, context_name, timeout: Optional[int] = None) -> client.AppsV1Api:
        _client = None
        try:
            api_client = self._get_client_for_context(context_name, timeout=timeout)
            _client = client.AppsV1Api(api_client)
        except KubeContextNotFound as e:
            logger.error(f"Failed to get app client:\n{e}")

        return _client

    def get_core_client(
        self,
        context_name: str,
        kubeconfig: Optional[KubeConfig] = None,
        timeout: Optional[int] = None,
    ) -> client.CoreV1Api:
        _client = None
        try:
            api_client = self._get_client_for_context(context_name, kubeconfig, timeout=timeout)
            _client = client.CoreV1Api(api_client)
        except KubeContextNotFound as e:
            logger.error(f"Failed to get core client:\n{e}")

        return _client

    def get_batch_client(
        self, context_name: str, timeout: Optional[int] = None
    ) -> client.BatchV1Api:
        _client = None
        try:
            api_client = self._get_client_for_context(context_name, timeout=timeout)
            _client = client.BatchV1Api(api_client)
        except KubeContextNotFound as e:
            logger.error(f"Failed to get batch client:\n{e}")

        return _client

    @lru_cache(maxsize=10)
    def _get_client_for_context(
        self, context: str, kubeconfig: Optional[KubeConfig] = None, timeout: Optional[int] = None
    ) -> client.ApiClient:
        """Create a new client configured for the specified context

        Args:
            context: The kubernetes context name
            kubeconfig: Optional kubeconfig override
            timeout: Optional timeout in seconds (uses default_timeout if not specified)
        """
        _kubeconfig = kubeconfig if kubeconfig else self.multi_config.kubeconfig

        if not _kubeconfig:
            raise KubeconfigNotFound(
                "No kubeconfig currently loaded and no override kubeconfig provided"
            )

        if context not in [c.name for c in _kubeconfig.contexts]:
            raise KubeContextNotFound(f"Context {context} does not exist in kubeconfig.")

        _timeout = timeout if timeout is not None else self.default_timeout
        return ClusterApiClient(context, kubeconfig=kubeconfig, timeout=_timeout)
