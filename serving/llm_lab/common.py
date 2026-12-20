import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RAW = RESULTS / "raw"
LOGS = RESULTS / "logs"
CONFIG = json.loads((ROOT / "inputs.json").read_text(encoding="utf-8"))
ENGINES = ("vllm", "sglang")
PORTS = {"vllm": 8001, "sglang": 8002}
PROBE_IMAGE = "nvidia/cuda@sha256:133c78a0575303be34164d0b90137a042172bdf60696af01a3c424ab402d86e2"


def path(key):
    return (ROOT / CONFIG[key]).resolve()


def read_json(file):
    return json.loads(Path(file).read_text(encoding="utf-8"))


def write_json(file, value):
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=file.parent, encoding="utf-8", delete=False) as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        temporary = Path(stream.name)
    try:
        os.replace(temporary, file)
    finally:
        temporary.unlink(missing_ok=True)


def read_jsonl(file):
    return [json.loads(line) for line in Path(file).read_text(encoding="utf-8").splitlines() if line.strip()]


def file_hash(file):
    digest = hashlib.sha256()
    with Path(file).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def decode(raw):
    if b"\x00" in raw[:40]:
        return raw.decode("utf-16-le", errors="replace").strip("\ufeff\r\n")
    return raw.decode("utf-8", errors="replace")


def command(args, timeout=120, check=True):
    result = subprocess.run([str(arg) for arg in args], cwd=ROOT, capture_output=True, timeout=timeout)
    stdout, stderr = decode(result.stdout), decode(result.stderr)
    value = {"command": list(map(str, args)), "returncode": result.returncode, "stdout": stdout, "stderr": stderr}
    if check and result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}): {args}\n{stderr}\n{stdout[-3000:]}")
    return value


def docker(*args, **kwargs):
    return command(["docker", *args], **kwargs)
