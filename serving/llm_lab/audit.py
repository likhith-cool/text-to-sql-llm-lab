"""Phase 0: audit the actual Windows/Linux GPU environment."""
import platform
import shutil
import sys
from datetime import datetime, timezone

from .common import ROOT, RESULTS, PROBE_IMAGE, command, docker, write_json


def attempt(args):
    try:
        return command(args, timeout=120, check=False)
    except (OSError, RuntimeError) as error:
        return {"command": args, "returncode": None, "error": str(error)}


def main():
    environment = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "host_os": platform.platform(), "host_kernel": platform.release(),
        "python": sys.version, "python_executable": sys.executable,
        "gpu": attempt(["nvidia-smi", "--query-gpu=name,driver_version,compute_cap,memory.total,memory.used", "--format=csv,noheader"]),
        "nvidia_smi": attempt(["nvidia-smi"]),
        "wsl": attempt(["wsl", "--list", "--verbose"]) if sys.platform == "win32" else None,
        "docker_version": attempt(["docker", "version", "--format", "{{json .}}"]),
        "docker_info": attempt(["docker", "info", "--format", "{{.OSType}} {{.KernelVersion}} {{.ServerVersion}} {{json .Runtimes}}"]),
    }
    try:
        usage = shutil.disk_usage(ROOT)
        environment["disk_bytes"] = {"total": usage.total, "free": usage.free, "used": usage.used}
    except OSError as exc:
        environment["disk_error"] = str(exc)
    probe = attempt(["docker", "run", "--rm", "--gpus", "all", PROBE_IMAGE, "nvidia-smi"])
    environment["docker_gpu_probe"] = probe
    environment["docker_gpu_works"] = probe.get("returncode") == 0 and "RTX 5060" in probe.get("stdout", "")
    environment["container_toolkit"] = "verified by successful GPU passthrough" if environment["docker_gpu_works"] else "GPU passthrough unverified"
    write_json(RESULTS / "env.json", environment)
    print(f"Environment: {RESULTS / 'env.json'}; Docker GPU works: {environment['docker_gpu_works']}")
    return int(not environment["docker_gpu_works"])


if __name__ == "__main__":
    raise SystemExit(main())
