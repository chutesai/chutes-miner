"""Cache cleanup: what CLEANUP_EXCLUDE keeps and what removing a cached repo takes with it."""

import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from chutes_cache_cleaner import cache_cleanup

STARTING_CHUTE = "11111111-1111-1111-1111-111111111111"
OTHER_CHUTE = "22222222-2222-2222-2222-222222222222"
DAY = 24 * 3600


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """A cache root whose repos are described by the directories under it."""
    last_accessed = {}

    def add(owner, repo_id, age_days, size_bytes=1024):
        hub = tmp_path / owner / "hub"
        repo_path = hub / f"models--{repo_id.replace('/', '--')}"
        repo_path.mkdir(parents=True)
        (repo_path / "weights.bin").write_bytes(b"x" * size_bytes)
        last_accessed[repo_path] = time.time() - age_days * DAY
        return repo_path

    def scan():
        repos = []
        for repo_path, accessed in last_accessed.items():
            if repo_path.exists():
                repos.append(
                    SimpleNamespace(
                        repo_id=repo_path.name.removeprefix("models--").replace("--", "/"),
                        repo_path=repo_path,
                        last_accessed=accessed,
                        size_on_disk=(repo_path / "weights.bin").stat().st_size,
                    )
                )
        return SimpleNamespace(size_on_disk=sum(r.size_on_disk for r in repos), repos=repos)

    monkeypatch.setattr(cache_cleanup, "scan_uuid_cache_dir", scan)
    monkeypatch.delenv("CIVITAI_HOME", raising=False)
    monkeypatch.setenv("CLEANUP_EXCLUDE", STARTING_CHUTE)
    return SimpleNamespace(root=tmp_path, add=add)


def test_the_starting_chutes_own_cache_is_kept_however_old(cache):
    own = cache.add(STARTING_CHUTE, "org/model", age_days=30)
    other = cache.add(OTHER_CHUTE, "org/model", age_days=30)

    cache_cleanup.clean_old_cache(max_age_days=5, max_size_gb=100)

    assert own.exists()
    assert not other.exists()


def test_the_starting_chutes_own_cache_is_kept_when_the_cache_is_over_its_size(cache):
    own = cache.add(STARTING_CHUTE, "org/big", age_days=0, size_bytes=4096)
    other = cache.add(OTHER_CHUTE, "org/small", age_days=0, size_bytes=1024)

    cache_cleanup.clean_old_cache(max_age_days=5, max_size_gb=0)

    assert own.exists()
    assert not other.exists()


def test_a_chute_directory_is_removed_whole(cache):
    repo = cache.add(OTHER_CHUTE, "org/model", age_days=30)
    chute_dir = repo.parent.parent
    (chute_dir / "civitai").mkdir()
    (chute_dir / "civitai" / "1.safetensors").write_bytes(b"x")
    (chute_dir / ".cache_complete").write_text("org/model\nrev")

    cache_cleanup.clean_old_cache(max_age_days=5, max_size_gb=100)

    assert not chute_dir.exists()


def test_a_removed_chute_directory_is_not_removed_twice(cache):
    cache.add(OTHER_CHUTE, "org/a", age_days=30)
    cache.add(OTHER_CHUTE, "org/b", age_days=30)

    cache_cleanup.clean_old_cache(max_age_days=5, max_size_gb=100)

    assert not (cache.root / OTHER_CHUTE).exists()


def test_nothing_is_removed_while_within_age_and_size(cache):
    paths = [
        cache.add(OTHER_CHUTE, "org/a", age_days=1),
        cache.add(STARTING_CHUTE, "org/b", age_days=1),
    ]

    cache_cleanup.clean_old_cache(max_age_days=5, max_size_gb=100)

    assert all(p.exists() for p in paths)


def test_without_an_exclusion_every_old_repo_is_removed(cache, monkeypatch):
    monkeypatch.delenv("CLEANUP_EXCLUDE")
    own = cache.add(STARTING_CHUTE, "org/model", age_days=30)

    cache_cleanup.clean_old_cache(max_age_days=5, max_size_gb=100)

    assert not own.exists()
    assert sorted(os.listdir(cache.root)) == []


def test_exclusion_matches_the_chute_directory_name_only():
    repo = SimpleNamespace(
        repo_id=f"org/{OTHER_CHUTE}", repo_path=Path(f"/cache/{OTHER_CHUTE}/hub/models--org--model")
    )
    elsewhere = SimpleNamespace(
        repo_id=f"org/{OTHER_CHUTE}",
        repo_path=Path(f"/cache/{STARTING_CHUTE}/hub/models--org--{OTHER_CHUTE}"),
    )

    assert cache_cleanup.should_exclude_repo(repo, OTHER_CHUTE) is True
    assert cache_cleanup.should_exclude_repo(repo, OTHER_CHUTE[:8]) is False
    assert cache_cleanup.should_exclude_repo(repo, None) is False
    assert cache_cleanup.should_exclude_repo(elsewhere, OTHER_CHUTE) is False


def test_only_chute_directories_are_scanned(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    (tmp_path / "hub" / "models--org--shared").mkdir(parents=True)
    (tmp_path / OTHER_CHUTE / "hub" / "models--org--model").mkdir(parents=True)
    scanned = []
    monkeypatch.setattr(
        cache_cleanup,
        "scan_cache_dir",
        lambda cache_dir: scanned.append(cache_dir) or SimpleNamespace(size_on_disk=0, repos=[]),
    )

    cache_cleanup.scan_uuid_cache_dir()

    assert scanned == [tmp_path / OTHER_CHUTE / "hub"]


def test_starting_chutes_directory_is_created_when_absent(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    monkeypatch.setenv("CLEANUP_EXCLUDE", STARTING_CHUTE)

    cache_cleanup.prepare_chute_dir()

    created = tmp_path / STARTING_CHUTE
    assert created.is_dir()
    assert created.stat().st_mode & 0o7777 == 0o2770


def test_existing_chute_directory_is_left_as_it_is(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    monkeypatch.setenv("CLEANUP_EXCLUDE", STARTING_CHUTE)
    existing = tmp_path / STARTING_CHUTE
    existing.mkdir()
    existing.chmod(0o755)
    (existing / "weights.bin").write_bytes(b"x")

    cache_cleanup.prepare_chute_dir()

    assert existing.stat().st_mode & 0o7777 == 0o755
    assert (existing / "weights.bin").read_bytes() == b"x"


@pytest.mark.parametrize("value", [None, "", "a/b", "../outside", "/absolute", ".."])
def test_no_directory_is_created_without_a_plain_chute_id(tmp_path, monkeypatch, value):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "cache"))
    (tmp_path / "cache").mkdir()
    if value is None:
        monkeypatch.delenv("CLEANUP_EXCLUDE", raising=False)
    else:
        monkeypatch.setenv("CLEANUP_EXCLUDE", value)

    cache_cleanup.prepare_chute_dir()

    assert list((tmp_path / "cache").iterdir()) == []
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cache"]


@pytest.fixture
def entry(tmp_path, monkeypatch):
    """main() against a cache root, with the GPU wait and the cleanup recorded, as a given uid."""
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    monkeypatch.setenv("CLEANUP_EXCLUDE", STARTING_CHUTE)
    calls = []
    monkeypatch.setattr(cache_cleanup, "wait_for_gpu_idle", lambda **kw: calls.append("wait"))
    monkeypatch.setattr(cache_cleanup, "clean_old_cache", lambda **kw: calls.append("clean"))

    def run(uid):
        monkeypatch.setattr(cache_cleanup.os, "geteuid", lambda: uid)
        cache_cleanup.main()
        return calls

    return run


def test_as_root_the_kubelets_chute_directory_is_opened_and_the_gpus_are_waited_on(tmp_path, entry):
    """A control node older than chutes-miner 0.8.1: the kubelet made the chute's directory as
    root (0755) and the chute runs as uid 1000."""
    chute = tmp_path / STARTING_CHUTE
    chute.mkdir(mode=0o755)

    calls = entry(0)

    assert chute.stat().st_mode & 0o7777 == 0o777
    assert (tmp_path / "hub").is_dir() and (tmp_path / "civitai").is_dir()
    assert calls == ["wait", "clean"]


def test_as_root_a_symlink_in_the_cache_is_not_followed(tmp_path, entry):
    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.write_text("x")
    outside.chmod(0o600)
    (tmp_path / "link").symlink_to(outside)

    entry(0)

    assert outside.stat().st_mode & 0o7777 == 0o600


def test_as_the_chute_user_the_cache_is_not_opened_and_no_gpu_is_waited_on(tmp_path, entry):
    other = tmp_path / OTHER_CHUTE
    other.mkdir(mode=0o750)

    calls = entry(1000)

    assert (tmp_path / STARTING_CHUTE).stat().st_mode & 0o7777 == 0o2770
    assert other.stat().st_mode & 0o7777 == 0o750
    assert not (tmp_path / "hub").exists()
    assert calls == ["clean"]
