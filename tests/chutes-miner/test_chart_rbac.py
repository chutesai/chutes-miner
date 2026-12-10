"""What the chutes-miner-gpu chart lets the miner and validator users do.

Renders the chart with helm and resolves every Role and ClusterRole bound to those users:
- Secrets: no list or watch anywhere (a list returns every Secret's data, including Helm release
  Secrets); the only access is get on miner-credentials in the release namespace, for the miner.
- Restarts: the miner may patch Deployments and DaemonSets in each namespace that runs them,
  which is what `kubectl rollout restart` needs.
"""

import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

CHART = Path(__file__).resolve().parents[2] / "charts" / "chutes-miner-gpu"
RELEASE_NAMESPACE = "chutes-system"
USERS = ("miner", "validator")
WORKLOAD_NAMESPACES = ("chutes-system", "attestation-system", "gpu-operator", "monitoring")


@pytest.fixture(scope="module")
def grants():
    """{user: [(namespace or None for cluster-wide, rule)]} from the rendered chart."""
    if shutil.which("helm") is None:
        pytest.skip("helm not available")
    rendered = subprocess.run(
        [
            "helm",
            "template",
            "chutes",
            str(CHART),
            "--namespace",
            RELEASE_NAMESPACE,
            "--set",
            "multiCluster=true",
            "--set",
            "minerCredentials.secretSeed=00",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    docs = [d for d in yaml.safe_load_all(rendered) if d]

    roles = {}
    for doc in docs:
        if doc["kind"] in ("Role", "ClusterRole"):
            namespace = doc["metadata"].get("namespace") if doc["kind"] == "Role" else None
            roles[(doc["kind"], namespace, doc["metadata"]["name"])] = doc.get("rules", [])

    result = {user: [] for user in USERS}
    for doc in docs:
        if doc["kind"] not in ("RoleBinding", "ClusterRoleBinding"):
            continue
        namespace = doc["metadata"].get("namespace") if doc["kind"] == "RoleBinding" else None
        ref = doc["roleRef"]
        role_namespace = namespace if ref["kind"] == "Role" else None
        rules = roles[(ref["kind"], role_namespace, ref["name"])]
        for subject in doc.get("subjects", []):
            if subject.get("kind") == "User" and subject["name"] in USERS:
                result[subject["name"]].extend((namespace, rule) for rule in rules)
    assert result["miner"], "no RBAC for the miner user was rendered; re-point this test"
    return result


def _covers(rule, group, resource, verb):
    return (
        group in rule.get("apiGroups", [])
        and any(r in (resource, "*") for r in rule.get("resources", []))
        and any(v in (verb, "*") for v in rule.get("verbs", []))
    )


def _allowed(grants, user, namespace, group, resource, verb, name=None):
    for scope, rule in grants[user]:
        if scope not in (None, namespace) or not _covers(rule, group, resource, verb):
            continue
        names = rule.get("resourceNames")
        if not names or name in names:
            return True
    return False


@pytest.mark.parametrize("user", USERS)
@pytest.mark.parametrize("verb", ["list", "watch"])
def test_no_user_lists_or_watches_secrets(grants, user, verb):
    for scope, rule in grants[user]:
        assert not _covers(rule, "", "secrets", verb), (user, scope, rule)


@pytest.mark.parametrize("user", USERS)
def test_secret_access_is_get_on_miner_credentials_in_the_release_namespace(grants, user):
    for scope, rule in grants[user]:
        if not any(r in ("secrets", "*") for r in rule.get("resources", [])):
            continue
        assert user == "miner", (user, scope, rule)
        assert scope == RELEASE_NAMESPACE, (scope, rule)
        assert rule.get("resourceNames") == ["miner-credentials"], rule
        assert set(rule.get("verbs", [])) == {"get"}, rule


def test_the_miner_reads_its_credentials(grants):
    assert _allowed(
        grants, "miner", RELEASE_NAMESPACE, "", "secrets", "get", name="miner-credentials"
    )
    assert not _allowed(
        grants,
        "miner",
        RELEASE_NAMESPACE,
        "",
        "secrets",
        "get",
        name="sh.helm.release.v1.chutes.v1",
    )
    assert not _allowed(
        grants, "validator", RELEASE_NAMESPACE, "", "secrets", "get", name="miner-credentials"
    )


@pytest.mark.parametrize("namespace", WORKLOAD_NAMESPACES)
@pytest.mark.parametrize("resource", ["deployments", "daemonsets"])
def test_the_miner_can_restart_workloads(grants, namespace, resource):
    assert _allowed(grants, "miner", namespace, "apps", resource, "patch")


@pytest.mark.parametrize("user", USERS)
@pytest.mark.parametrize("verb", ["update", "patch"])
def test_no_user_changes_a_node(grants, user, verb):
    assert not _allowed(grants, user, None, "", "nodes", verb)
