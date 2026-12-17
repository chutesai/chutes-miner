"""HF/CivitAI cache cleanup. Run as module: python -m chutes_cache_cleaner.cache_cleanup"""

import os
import subprocess
import time
import shutil
from pathlib import Path
from types import SimpleNamespace

from huggingface_hub import scan_cache_dir


def wait_for_gpu_idle(
    timeout_seconds: int = 180,
    poll_interval: int = 5,
    vram_threshold_mib: int = 1024,
) -> None:
    """
    Poll nvidia-smi until no processes are using the visible GPUs and VRAM is below
    threshold (driver overhead ~100-200 MiB persists, so we use a threshold not 0).
    No-op if nvidia-smi is unavailable (e.g. standalone cache cleanup without GPUs).
    """
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            procs = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-compute-apps=pid",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if procs.returncode != 0:
                print(f"nvidia-smi failed: {procs.stderr}")
                time.sleep(poll_interval)
                continue

            pids = [p.strip() for p in procs.stdout.splitlines() if p.strip()]

            mem = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            used_mibs = []
            if mem.returncode == 0:
                for line in mem.stdout.strip().splitlines():
                    line = line.strip()
                    if line:
                        try:
                            used_mibs.append(int(line.split()[0]))
                        except (ValueError, IndexError):
                            used_mibs.append(vram_threshold_mib + 1)

            vram_ok = not used_mibs or all(m <= vram_threshold_mib for m in used_mibs)

            if not pids and vram_ok:
                print(f"GPUs idle: no compute processes, VRAM <= {vram_threshold_mib} MiB")
                return

            if pids:
                print(f"Waiting for GPUs: compute processes pids={pids}")
            if not vram_ok:
                print(f"Waiting for GPUs: VRAM {used_mibs} MiB (threshold {vram_threshold_mib})")
        except FileNotFoundError:
            return  # nvidia-smi not available, not in GPU context
        except subprocess.TimeoutExpired as exc:
            print(f"nvidia-smi timeout: {exc}")
            time.sleep(poll_interval)
            continue

        time.sleep(poll_interval)

    print(f"Timeout waiting for GPU idle after {timeout_seconds}s")


def get_dir_size(path):
    total = 0
    with os.scandir(path) as it:
        for entry in it:
            if entry.is_file():
                total += entry.stat().st_size
            elif entry.is_dir():
                total += get_dir_size(entry.path)
    return total


def chute_dir(repo):
    """The chute directory a cached repo is in: <cache>/<chute_id>/hub/<repo>."""
    return repo.repo_path.parent.parent


def should_exclude_repo(repo, exclude_pattern):
    """Check if repo is in the chute directory named by CLEANUP_EXCLUDE (a chute ID)"""
    if not exclude_pattern:
        return False
    return chute_dir(repo).name.lower() == exclude_pattern.lower()


def clean_safetensors_dir(dir_path, max_age_days, max_size_gb):
    if not dir_path or not os.path.exists(dir_path):
        return
    exclude_pattern = os.getenv("CLEANUP_EXCLUDE")
    dir_size = get_dir_size(dir_path)
    max_size_bytes = max_size_gb * 1024 * 1024 * 1024
    cutoff_time = time.time() - (max_age_days * 24 * 3600)
    print(f"Current CivitAI directory size: {dir_size / 1024**3:.2f}GB")
    if exclude_pattern:
        print(f"Excluding directories containing: {exclude_pattern}")
    for file in Path(dir_path).glob("*.safetensors"):
        # Check if file is in an excluded directory
        if exclude_pattern and exclude_pattern.lower() in str(file.parent).lower():
            print(f"Skipping excluded file: {file.name}")
            continue
        last_accessed = os.path.getatime(file)
        if last_accessed < cutoff_time:
            file_size = os.path.getsize(file)
            print(
                f"Removing old safetensors: {file.name} ({file_size / 1024**3:.2f}GB, "
                f"last accessed: {time.strftime('%Y-%m-%d', time.localtime(last_accessed))})"
            )
            os.remove(file)
    dir_size = get_dir_size(dir_path)
    if dir_size > max_size_bytes:
        files = [(f, os.path.getsize(f)) for f in Path(dir_path).glob("*.safetensors")]
        # Filter out excluded files
        if exclude_pattern:
            files = [
                (f, size)
                for f, size in files
                if exclude_pattern.lower() not in str(f.parent).lower()
            ]
        files.sort(key=lambda x: x[1], reverse=True)
        for file_path, size in files:
            if os.path.exists(file_path):
                print(f"Removing large safetensors: {file_path.name} ({size / 1024**3:.2f}GB)")
                os.remove(file_path)
                dir_size = get_dir_size(dir_path)
                if dir_size <= max_size_bytes:
                    break


def scan_uuid_cache_dir():
    hub_dirs = []

    cache_base = os.getenv("HF_HOME", "/cache")

    for item in Path(cache_base).iterdir():
        if item.is_dir() and len(item.name) == 36:  # UUID
            uuid_hub = item / "hub"
            if uuid_hub.exists() and list(uuid_hub.glob("models--*")):
                hub_dirs.append(uuid_hub)

    # Process each hub directory
    size_on_disk = 0
    all_repos = []

    if hub_dirs:
        for hub_dir in hub_dirs:
            try:
                cache_info = scan_cache_dir(cache_dir=hub_dir)
                print(f"Cache in {hub_dir}: {cache_info.size_on_disk / 1024**3:.2f}GB")
                size_on_disk += cache_info.size_on_disk
                all_repos.extend(cache_info.repos)
            except Exception as e:
                print(f"Error scanning {hub_dir}: {e}")
    else:
        print("No HuggingFace cache directories found")

    return SimpleNamespace(size_on_disk=size_on_disk, repos=all_repos)


def prepare_chute_dir():
    """Create the starting chute's cache directory (named by CLEANUP_EXCLUDE) when absent."""
    chute_id = os.getenv("CLEANUP_EXCLUDE")
    if not chute_id or Path(chute_id).name != chute_id:
        return
    path = Path(os.getenv("HF_HOME", "/cache")) / chute_id
    if not path.exists():
        path.mkdir()
        path.chmod(0o2770)


def clean_old_cache(max_age_days=5, max_size_gb=100):
    # Clean HuggingFace cache
    cache_info = scan_uuid_cache_dir()
    max_size_bytes = max_size_gb * 1024 * 1024 * 1024
    cutoff_time = time.time() - (max_age_days * 24 * 3600)
    exclude_pattern = os.getenv("CLEANUP_EXCLUDE")
    print(f"Current HF cache size: {cache_info.size_on_disk / 1024**3:.2f}GB")
    if exclude_pattern:
        print(f"Excluding chute directory: {exclude_pattern}")

    repos = sorted(cache_info.repos, key=lambda r: r.last_accessed)
    for repo in repos:
        # Skip repos that match the exclude pattern
        if should_exclude_repo(repo, exclude_pattern):
            print(f"Skipping excluded repo: {repo.repo_id}")
            continue
        if repo.last_accessed < cutoff_time and repo.repo_path.exists():
            print(
                f"Removing old cache: {repo.repo_id} ({repo.size_on_disk / 1024**3:.2f}GB\n"
                f"\tlast accessed: {time.strftime('%Y-%m-%d', time.localtime(repo.last_accessed))}\n"
                f"\t{chute_dir(repo)}"
            )
            shutil.rmtree(chute_dir(repo))
    cache_info = scan_uuid_cache_dir()
    if cache_info.size_on_disk > max_size_bytes:
        repos = sorted(cache_info.repos, key=lambda r: r.size_on_disk, reverse=True)
        for repo in repos:
            # Skip repos that match the exclude pattern
            if should_exclude_repo(repo, exclude_pattern):
                print(f"Skipping excluded repo: {repo.repo_id}")
                continue
            if repo.repo_path.exists():
                print(
                    f"Removing large cache: {repo.repo_id} "
                    f"({repo.size_on_disk / 1024**3:.2f}GB) [{chute_dir(repo)}]"
                )
                shutil.rmtree(chute_dir(repo))
                cache_info = scan_uuid_cache_dir()
                if cache_info.size_on_disk <= max_size_bytes:
                    break

    civitai_dir = os.getenv("CIVITAI_HOME")
    if civitai_dir:
        clean_safetensors_dir(civitai_dir, max_age_days, max_size_gb)


def prepare_legacy_cache():
    """What the cache cleaner did before 0.3.0, for a control node older than chutes-miner 0.8.1.

    Only such a control node runs cache-init as root: it has the kubelet create the chute's
    directory as root, open to the chute's uid only through this chmod, and gives cache-init the
    chute's GPUs to wait on. Remove once every control node runs 0.8.1.
    """
    cache = Path(os.getenv("HF_HOME", "/cache"))
    for name in ("hub", "civitai"):
        (cache / name).mkdir(parents=True, exist_ok=True)
    # chmod -R does not follow symlinks below the root it is given.
    subprocess.run(["chmod", "-R", "777", str(cache)], check=True)


def main():
    legacy = os.geteuid() == 0
    # Not inside the try below: a chute cannot start without its cache directory.
    if legacy:
        prepare_legacy_cache()
    prepare_chute_dir()
    try:
        if legacy:
            wait_for_gpu_idle(timeout_seconds=180)  # 3 min, matches chute shutdown grace
        clean_old_cache(
            max_age_days=int(os.getenv("CACHE_MAX_AGE_DAYS", "5")),
            max_size_gb=int(os.getenv("CACHE_MAX_SIZE_GB", "500")),
        )
    except Exception as exc:
        print(f"Error cleaning up cache: {exc}")


if __name__ == "__main__":
    main()
