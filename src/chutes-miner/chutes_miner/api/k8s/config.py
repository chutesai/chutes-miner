import json
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from chutes_miner.api.database import get_sync_session
from chutes_common.auth import sign_request
from chutes_common.schemas.server import Server
from loguru import logger
from sqlalchemy import select
import yaml
from typing import Callable, Dict, List, Optional
import inspect
import weakref


AGENT_TIMEOUT_SECONDS = 15


@dataclass(frozen=True)
class KubeCluster:
    """Represents a Kubernetes cluster configuration"""

    name: str
    server: str
    certificate_authority_data: Optional[str] = None
    insecure_skip_tls_verify: Optional[bool] = None

    @classmethod
    def from_dict(cls, name: str, cluster_dict: dict) -> "KubeCluster":
        return cls(
            name=name,
            server=cluster_dict["server"],
            certificate_authority_data=cluster_dict.get("certificate-authority-data"),
            insecure_skip_tls_verify=cluster_dict.get("insecure-skip-tls-verify"),
        )

    def to_dict(self) -> dict:
        cluster_dict = {"server": self.server}
        if self.certificate_authority_data:
            cluster_dict["certificate-authority-data"] = self.certificate_authority_data
        if self.insecure_skip_tls_verify is not None:
            cluster_dict["insecure-skip-tls-verify"] = self.insecure_skip_tls_verify
        return cluster_dict


@dataclass(frozen=True)
class KubeUser:
    """Represents a Kubernetes user configuration"""

    name: str
    token: Optional[str] = None
    client_certificate_data: Optional[str] = None
    client_key_data: Optional[str] = None
    username: Optional[str] = None
    password: Optional[str] = None

    @classmethod
    def from_dict(cls, name: str, user_dict: dict) -> "KubeUser":
        return cls(
            name=name,
            token=user_dict.get("token"),
            client_certificate_data=user_dict.get("client-certificate-data"),
            client_key_data=user_dict.get("client-key-data"),
            username=user_dict.get("username"),
            password=user_dict.get("password"),
        )

    def to_dict(self) -> dict:
        user_dict = {}
        if self.token:
            user_dict["token"] = self.token
        if self.client_certificate_data:
            user_dict["client-certificate-data"] = self.client_certificate_data
        if self.client_key_data:
            user_dict["client-key-data"] = self.client_key_data
        if self.username:
            user_dict["username"] = self.username
        if self.password:
            user_dict["password"] = self.password
        return user_dict


@dataclass(frozen=True)
class KubeContext:
    """Represents a Kubernetes context configuration"""

    name: str
    cluster: KubeCluster
    user: KubeUser
    namespace: str = "default"

    @classmethod
    def from_dict(
        cls,
        name: str,
        context_dict: dict,
        clusters: Dict[str, KubeCluster],
        users: Dict[str, KubeUser],
    ) -> "KubeContext":
        cluster_name = context_dict["cluster"]
        user_name = context_dict["user"]

        if cluster_name not in clusters:
            raise ValueError(f"Cluster {cluster_name} not found")
        if user_name not in users:
            raise ValueError(f"User {user_name} not found")

        return cls(
            name=name,
            cluster=clusters[cluster_name],
            user=users[user_name],
            namespace=context_dict.get("namespace", "default"),
        )

    def to_dict(self) -> dict:
        return {"cluster": self.cluster.name, "user": self.user.name, "namespace": self.namespace}


@dataclass
class KubeConfig:
    """Top-level Kubernetes configuration object"""

    apiVersion: str = "v1"
    kind: str = "Config"
    current_context: Optional[str] = None
    preferences: dict = field(default_factory=dict)
    clusters: list[KubeCluster] = field(default_factory=list)
    contexts: list[KubeContext] = field(default_factory=list)
    users: list[KubeUser] = field(default_factory=list)

    def __hash__(self):
        # Hash based on immutable content
        return hash(
            (
                self.apiVersion,
                self.kind,
                tuple([c.name for c in self.clusters]),  # Convert lists to tuples
                tuple([c.name for c in self.contexts]),
                tuple([c.name for c in self.users]),
            )
        )

    @classmethod
    def from_dict(cls, config_dict: dict) -> "KubeConfig":
        """Create KubeConfig from dictionary"""
        # Parse clusters
        clusters = []
        for cluster_dict in config_dict.get("clusters", []):
            cluster = KubeCluster.from_dict(cluster_dict["name"], cluster_dict["cluster"])
            clusters.append(cluster)

        # Parse users
        users = []
        for user_dict in config_dict.get("users", []):
            user = KubeUser.from_dict(user_dict["name"], user_dict["user"])
            users.append(user)

        # Create lookup dictionaries for context creation
        cluster_lookup = {c.name: c for c in clusters}
        user_lookup = {u.name: u for u in users}

        # Parse contexts
        contexts = []
        for context_dict in config_dict.get("contexts", []):
            context = KubeContext.from_dict(
                context_dict["name"], context_dict["context"], cluster_lookup, user_lookup
            )
            contexts.append(context)

        return cls(
            apiVersion=config_dict.get("apiVersion", "v1"),
            kind=config_dict.get("kind", "Config"),
            current_context=config_dict.get("current-context"),
            preferences=config_dict.get("preferences", {}),
            clusters=clusters,
            contexts=contexts,
            users=users,
        )

    def to_dict(self) -> dict:
        """Convert KubeConfig to dictionary format"""
        config_dict = {
            "apiVersion": self.apiVersion,
            "kind": self.kind,
            "clusters": [
                {"name": cluster.name, "cluster": cluster.to_dict()} for cluster in self.clusters
            ],
            "users": [{"name": user.name, "user": user.to_dict()} for user in self.users],
            "contexts": [
                {"name": context.name, "context": context.to_dict()} for context in self.contexts
            ],
        }

        if self.current_context:
            config_dict["current-context"] = self.current_context

        if self.preferences:
            config_dict["preferences"] = self.preferences

        return config_dict

    def get_cluster(self, name: str) -> Optional[KubeCluster]:
        """Get cluster by name"""
        return next((c for c in self.clusters if c.name == name), None)

    def get_user(self, name: str) -> Optional[KubeUser]:
        """Get user by name"""
        return next((u for u in self.users if u.name == name), None)

    def get_context(self, name: str) -> Optional[KubeContext]:
        """Get context by name"""
        return next((c for c in self.contexts if c.name == name), None)

    def _add_cluster(self, cluster: KubeCluster):
        """Add or update a cluster"""
        # Remove existing cluster with same name
        self.clusters = [c for c in self.clusters if c.name != cluster.name]
        self.clusters.append(cluster)

    def _add_user(self, user: KubeUser):
        """Add or update a user"""
        # Remove existing user with same name
        self.users = [u for u in self.users if u.name != user.name]
        self.users.append(user)

    def _add_context(self, context: KubeContext):
        """Add or update a context"""
        # Remove existing context with same name
        self.contexts = [c for c in self.contexts if c.name != context.name]
        self.contexts.append(context)
        # Ensure cluster and user exist, overwrite if conflicts
        self._add_cluster(context.cluster)
        self._add_user(context.user)

        # Set as current context if none set
        if not self.current_context:
            self.current_context = context.name

    def remove_context(self, context_name: str) -> bool:
        """Remove a context and orphaned clusters/users"""
        context = self.get_context(context_name)
        if not context:
            return False

        # Remove context
        self.contexts = [c for c in self.contexts if c.name != context_name]

        # Update current context if it was the removed one
        if self.current_context == context_name:
            self.current_context = self.contexts[0].name if self.contexts else None

        # Check if cluster/user are still referenced
        cluster_referenced = any(ctx.cluster.name == context.cluster.name for ctx in self.contexts)
        user_referenced = any(ctx.user.name == context.user.name for ctx in self.contexts)

        if not cluster_referenced:
            self.clusters = [c for c in self.clusters if c.name != context.cluster.name]
        if not user_referenced:
            self.users = [u for u in self.users if u.name != context.user.name]

        return True

    def merge(self, other: "KubeConfig"):
        """Merge another KubeConfig into this one"""
        # Direct merge without prefixing
        for cluster in other.clusters:
            self._add_cluster(cluster)
        for user in other.users:
            self._add_user(user)
        for context in other.contexts:
            self._add_context(context)


def fetch_kubeconfig_from_agent(agent_url: str) -> KubeConfig:
    """Fetch the current kubeconfig from the agent on a server."""
    headers, _ = sign_request(purpose="registration", management=True)
    request = urllib.request.Request(f"{agent_url.rstrip('/')}/config/kubeconfig", headers=headers)
    with urllib.request.urlopen(request, timeout=AGENT_TIMEOUT_SECONDS) as response:
        data = json.loads(response.read())
    return KubeConfig.from_dict(yaml.safe_load(data["kubeconfig"]))


class MultiClusterKubeConfig:
    _instance: Optional["MultiClusterKubeConfig"] = None

    # Shortest and longest wait between refresh attempts for one server.
    refresh_min_interval: float = 30.0
    refresh_max_interval: float = 600.0

    def __init__(self):
        if not hasattr(self, "_kubeconfig"):
            # Only set once to ensure we don't overwrite
            # when getting the singleton
            self._kubeconfig: Optional[KubeConfig] = None
            # Per server (context name), references to the callbacks to call when its
            # kubeconfig changes. Each reference returns the callback, or None once it is gone.
            self._context_update_callbacks: Dict[
                str, List[Callable[[], Optional[Callable[[], None]]]]
            ] = {}
            # Refresh attempts per server are spaced out; see refresh().
            self._refresh_lock = threading.Lock()
            self._next_refresh: Dict[str, float] = {}
            self._refresh_interval: Dict[str, float] = {}
            self._load()

    def __new__(cls, *args, **kwargs):
        """
        Factory method that creates either a SingleClusterK8sOperator or KarmadaK8sOperator
        based on the detected infrastructure.
        """
        # If we don't have an instance, set it (singleton)
        if cls._instance is None:
            cls._instance = super().__new__(MultiClusterKubeConfig)

        return cls._instance

    def _load(self):
        if self._kubeconfig:
            return

        try:
            with get_sync_session() as session:
                servers = (session.execute(select(Server))).unique().scalars()
                self._kubeconfig = KubeConfig()
                for server in servers:
                    server_config = KubeConfig.from_dict(yaml.safe_load(server.kubeconfig))
                    self._kubeconfig.merge(server_config)

        except Exception as err:
            raise RuntimeError(f"Failed to load multicluster kubeconfig from DB: {err}")

    @property
    def kubeconfig(self) -> KubeConfig:
        return self._kubeconfig

    @property
    def context_names(self) -> List[str]:
        """Get list of available context names"""
        return [ctx.name for ctx in self._kubeconfig.contexts]

    @property
    def contexts(self) -> List[KubeContext]:
        """Get list of available contexts"""
        return self._kubeconfig.contexts

    @property
    def clusters(self) -> List[KubeCluster]:
        """Get list of available contexts"""
        return self._kubeconfig.clusters

    @property
    def users(self) -> List[KubeUser]:
        """Get list of available contexts"""
        return self._kubeconfig.users

    def get_context(self, context_name: str) -> KubeContext:
        if context_name not in self.context_names:
            raise ValueError(f"Context {context_name} not found")

        return next((ctx for ctx in self.contexts if ctx.name == context_name))

    def on_context_update(self, context_name: str, callback: Callable[[], None]) -> None:
        """
        Have callback() called whenever the kubeconfig for this context (a server) is replaced.
        A bound method is held weakly, so registering it does not keep its object alive.
        """
        if inspect.ismethod(callback):
            reference = weakref.WeakMethod(callback)
        else:
            reference = lambda: callback  # noqa: E731
        self._context_update_callbacks.setdefault(context_name, []).append(reference)

    def _notify(self, context_name: str) -> None:
        alive = []
        for reference in self._context_update_callbacks.get(context_name, []):
            callback = reference()
            if callback is not None:
                alive.append(reference)
                callback()
        if context_name in self._context_update_callbacks:
            self._context_update_callbacks[context_name] = alive

    def add_config(self, other_config: KubeConfig):
        """Add a cluster configuration to the consolidated config"""
        before = {ctx.name: ctx for ctx in self.kubeconfig.contexts}

        # Merge with prefix to avoid naming conflicts
        self.kubeconfig.merge(other_config)
        logger.debug(
            f"Add config for {', '.join([c.name for c in other_config.clusters])} from kubeconfig."
        )

        for context in other_config.contexts:
            if before.get(context.name) != context:
                self._notify(context.name)

    def refresh(self, context_name: str) -> bool:
        """
        Bring the kubeconfig for one server (context) up to date, for when its cluster no longer
        accepts the one held here: a server's cluster issues new credentials when it is set up
        again, for example after the server restarts. Returns True when the kubeconfig changed,
        which also runs the callbacks registered with on_context_update().

        Attempts for a server are spaced out, starting at refresh_min_interval and doubling up
        to refresh_max_interval while they keep finding nothing newer, so a server that is down
        or misconfigured is not asked over and over. One attempt runs at a time.
        """
        with self._refresh_lock:
            now = time.monotonic()
            if now < self._next_refresh.get(context_name, 0.0):
                logger.debug(f"Kubeconfig refresh for {context_name} skipped: attempted recently")
                return False

            try:
                changed = self._refresh(context_name)
            except Exception as exc:
                logger.warning(f"Kubeconfig refresh for {context_name} failed: {exc}")
                changed = False

            if changed:
                interval = self.refresh_min_interval
            else:
                interval = min(
                    self._refresh_interval.get(context_name, self.refresh_min_interval / 2) * 2,
                    self.refresh_max_interval,
                )
            self._refresh_interval[context_name] = interval
            self._next_refresh[context_name] = now + interval
            return changed

    def _refresh(self, context_name: str) -> bool:
        """
        Take the server's kubeconfig from the database when another process has already stored
        a newer one, otherwise from the server's agent, storing what the agent returns.
        """
        current = self.kubeconfig.get_context(context_name)

        with get_sync_session() as session:
            # The context is named after the server.
            server = (
                session.execute(select(Server).where(Server.name == context_name))
                .unique()
                .scalar_one_or_none()
            )
            if server is None:
                logger.warning(f"Kubeconfig refresh: no server named {context_name}")
                return False

            if server.kubeconfig:
                stored = KubeConfig.from_dict(yaml.safe_load(server.kubeconfig))
                stored_context = stored.get_context(context_name)
                if stored_context is not None and stored_context != current:
                    self.add_config(stored)
                    logger.info(f"Loaded newer kubeconfig for {context_name} from the database")
                    return True

            if not server.agent_api:
                logger.warning(f"Kubeconfig refresh: server {context_name} has no agent address")
                return False

            fetched = fetch_kubeconfig_from_agent(server.agent_api)
            fetched_context = fetched.get_context(context_name)
            if fetched_context is None:
                logger.warning(
                    f"Kubeconfig refresh: agent for {context_name} returned no context of that name"
                )
                return False
            if fetched_context == current:
                logger.info(f"Kubeconfig for {context_name} is already the agent's current one")
                return False

            server.kubeconfig = json.dumps(fetched.to_dict())
            session.commit()
            self.add_config(fetched)
            logger.info(f"Refreshed kubeconfig for {context_name} from its agent")
            return True

    def remove_config(self, context: str):
        self.kubeconfig.remove_context(context)
        logger.debug(f"Removed config for {context} from kubeconfig.")

    def set_context(self, context_name: str):
        """Set the current context"""
        if context_name not in self.context_names:
            raise ValueError(f"Context {context_name} not found")
        self._kubeconfig.current_context = context_name
