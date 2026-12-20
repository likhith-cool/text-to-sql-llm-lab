"""Discover official engine flags; launch exactly one local GPU engine at a time."""
import argparse
import asyncio
import json
import re
import time
from datetime import datetime, timezone

import httpx

from .common import ROOT, RESULTS, LOGS, CONFIG, ENGINES, PORTS, docker, read_json, read_jsonl, write_json
from .gpu import serving_sample as sample, wait_released
from .client import completion, load_tokenizer
from filelock import FileLock

IMAGE_TAGS = {"vllm": "vllm/vllm-openai:latest", "sglang": "lmsysorg/sglang:latest", "prometheus": "prom/prometheus:latest", "grafana": "grafana/grafana:latest", "exporter-base": "python:3.12-slim"}
LOCK = ROOT / "images.lock.json"
ACTIVE = RESULTS / "active.json"
NETWORK = "llm-serving-lab"
LIFECYCLE = FileLock(str(RESULTS/"lifecycle.lock"),timeout=600)


def discover():
    LOGS.mkdir(parents=True, exist_ok=True)
    locked = read_json(LOCK) if LOCK.exists() else {}
    for component, tag in IMAGE_TAGS.items():
        image = locked.get(component, {}).get("image") or tag
        info = docker("image", "inspect", image, "--format", "{{json .}}", check=False)
        if info["returncode"]:
            docker("pull", image, timeout=1800)
            info = docker("image", "inspect", image, "--format", "{{json .}}")
        metadata = json.loads(info["stdout"])
        digest = metadata["RepoDigests"][0]
        locked[component] = {"image": digest, "image_id": metadata["Id"], "size_bytes": metadata["Size"]}
    write_json(LOCK, locked)
    for engine in ENGINES:
        image = locked[engine]["image"]
        distribution = engine
        version_code = f"import json, importlib.metadata as m, torch; print(json.dumps(dict(version=m.version('{distribution}'),torch=torch.__version__,cuda=torch.version.cuda,capability=torch.cuda.get_device_capability(),bf16=torch.cuda.is_bf16_supported(),arch_list=torch.cuda.get_arch_list()))); x=torch.ones((8,8),device='cuda',dtype=torch.bfloat16); print(float((x@x).sum()))"
        if engine == "vllm":
            # The official image's console script may use an image-local venv.
            interpreter = docker("run", "--rm", "--entrypoint", "/bin/sh", image, "-c", 'head -n 1 "$(command -v vllm)"', timeout=60)
            python = interpreter["stdout"].strip().removeprefix("#!")
        else:
            python = "python"
        probe = docker("run", "--rm", "--gpus", "all", "--entrypoint", python, image, "-c", version_code, timeout=180, check=False)
        write_json(RESULTS / f"{engine}-gpu-runtime.json", probe)
        if probe["returncode"]:
            print(f"{engine} GPU runtime probe failed: {probe['stderr'][-600:]}")
        else:
            for line in probe["stdout"].splitlines():
                if line.startswith("{"):
                    locked[engine].update(json.loads(line))
        args = ["--entrypoint", "vllm", image, "serve", "--help=all"] if engine == "vllm" else ["--entrypoint", "python", image, "-m", "sglang.launch_server", "--help"]
        help_result = docker("run", "--rm", "--gpus", "all", *args, timeout=180, check=False)
        if help_result["returncode"] and engine == "vllm":
            help_result = docker("run", "--rm", "--gpus", "all", "--entrypoint", "vllm", image, "serve", "--help", timeout=180, check=False)
        (RESULTS / f"{engine}-help.txt").write_text(help_result["stdout"] + "\n" + help_result["stderr"], encoding="utf-8")
        if help_result["returncode"]:
            raise RuntimeError(f"{engine} --help failed; inspect results/{engine}-help.txt")
        print(f"{engine}: {locked[engine].get('version','version probe failed')} {locked[engine]['image']}", flush=True)
    for component, program in [("prometheus", "/bin/prometheus"), ("grafana", "/usr/share/grafana/bin/grafana")]:
        version = docker("run", "--rm", "--entrypoint", program, locked[component]["image"], "--version", timeout=60, check=False)
        locked[component]["version_output"] = version["stdout"] + version["stderr"]
    write_json(LOCK, locked)


def supported(help_text, flag):
    return bool(re.search(r"(?<![\w-])" + re.escape(flag) + r"(?![\w-])", help_text))


def engine_flags(engine, prefix_cache, max_sequences, fraction):
    help_text = (RESULTS / f"{engine}-help.txt").read_text(encoding="utf-8")
    context = read_json(RESULTS / "prompts.json")["context_length"]
    dtype = read_json(RESULTS / "model.json")["dtype"]
    flags = []
    def required(flag, value=None):
        if not supported(help_text, flag):
            raise RuntimeError(f"{engine} does not advertise required flag {flag}; inspect its live help")
        flags.append(flag)
        if value is not None:
            flags.append(str(value))
    if engine == "vllm":
        command_args = ["serve", "/model"]
        required("--host", "0.0.0.0"); required("--port", 8000); required("--served-model-name", "sql-3b")
        required("--dtype", dtype); required("--max-model-len", context); required("--gpu-memory-utilization", fraction)
        required("--kv-cache-dtype", dtype); required("--stream-interval", 1)
        required("--max-num-seqs", max_sequences); required("--seed", CONFIG["seed"])
        # The discovered extensible-cache allocator failed during warmup on
        # this WSL2 GPU. Fixed allocation matches SGLang's static allocation.
        if supported(help_text, "--disable-extensible-kv-cache"):
            required("--disable-extensible-kv-cache")
        if CONFIG.get("matched_kv_tokens"):
            architecture = read_json(ROOT/"models/merged/config.json")
            head_size = architecture["hidden_size"] // architecture["num_attention_heads"]
            bytes_per_token = 2 * architecture["num_hidden_layers"] * architecture["num_key_value_heads"] * head_size * 2
            required("--block-size", CONFIG["kv_block_tokens"])
            required("--kv-cache-memory-bytes", CONFIG["matched_kv_tokens"] * bytes_per_token)
        required("--enable-prefix-caching" if prefix_cache else "--disable-prefix-caching" if supported(help_text, "--disable-prefix-caching") else "--no-enable-prefix-caching")
        required("--enable-chunked-prefill"); required("--max-num-batched-tokens", CONFIG["chunked_prefill_tokens"])
        required("--enforce-eager"); required("--scheduling-policy", "fcfs")
        if supported(help_text, "--generation-config"): required("--generation-config", "vllm")
        entry = "vllm"
    else:
        command_args = ["-m", "sglang.launch_server"]
        required("--model-path", "/model"); required("--host", "0.0.0.0"); required("--port", 8000)
        required("--served-model-name", "sql-3b"); required("--dtype", dtype); required("--context-length", context)
        required("--kv-cache-dtype", dtype if dtype == "bfloat16" else "auto"); required("--stream-interval", 1)
        if supported(help_text,"--sampling-defaults"):required("--sampling-defaults","openai")
        required("--mem-fraction-static", fraction); required("--max-running-requests", max_sequences)
        if CONFIG.get("matched_kv_tokens"):
            required("--page-size", CONFIG["kv_block_tokens"])
            required("--max-total-tokens", CONFIG["matched_kv_tokens"])
        required("--random-seed", CONFIG["seed"]); required("--enable-metrics")
        if not prefix_cache: required("--disable-radix-cache")
        elif supported(help_text, "--enable-radix-cache"): required("--enable-radix-cache")
        elif not supported(help_text, "--disable-radix-cache"): raise RuntimeError("SGLang does not advertise a radix-cache switch")
        required("--chunked-prefill-size", CONFIG["chunked_prefill_tokens"])
        if supported(help_text, "--disable-cuda-graph"):
            required("--disable-cuda-graph")
        else:
            required("--disable-prefill-cuda-graph"); required("--disable-decode-cuda-graph")
        required("--max-prefill-tokens", CONFIG["chunked_prefill_tokens"])
        required("--schedule-policy", "fcfs")
        entry = "python"
    return entry, command_args + flags


def ensure_network():
    if docker("network", "inspect", NETWORK, check=False)["returncode"]:
        docker("network", "create", NETWORK)


@LIFECYCLE
def stop():
    state = read_json(ACTIVE) if ACTIVE.exists() else {}
    baseline = state.get("baseline_gpu_mib")
    if baseline is None and (RESULTS/"idle-gpu.json").exists():
        baseline=read_json(RESULTS/"idle-gpu.json")["memory_used_mib"]
    for engine in ENGINES:
        name = f"llmlab-{engine}"
        if docker("inspect", name, check=False)["returncode"] == 0:
            logs = docker("logs", name, check=False)
            LOGS.mkdir(parents=True, exist_ok=True)
            launch_id = state.get("launch_id", f"{engine}-unknown")
            (LOGS / f"{launch_id}.log").write_text(logs["stdout"] + "\n" + logs["stderr"], encoding="utf-8")
            docker("rm", "-f", name, timeout=120)
    if baseline is None:baseline=sample()["memory_used_mib"]
    released = wait_released(baseline, CONFIG["gpu_release_tolerance_mib"], reader=sample)
    write_json(RESULTS / "last-teardown.json", {"previous": state, "observations": released, "released": True})
    ACTIVE.unlink(missing_ok=True)


def capacity(log):
    patterns = [r"GPU KV cache size:\s*([\d,]+)\s*tokens", r"max_total_num_tokens\s*[=:]\s*([\d,]+)", r"KV cache.*capacity[^\d]*([\d,]+)\s*tokens"]
    for line in log.splitlines():
        for pattern in patterns:
            match = re.search(pattern, line, flags=re.I)
            if match:
                return int(match.group(1).replace(",", "")), line
    return None, None


async def smoke(engine, launch_id):
    ids = read_json(ROOT / "data" / "eval_ids.json")[:5]
    rows = {row["id"]: row for row in read_jsonl(ROOT / "data" / "prompts.jsonl")}
    tokenizer = load_tokenizer()
    async with httpx.AsyncClient(timeout=None, trust_env=False) as client:
        samples = []
        first_success = None
        for index, id in enumerate(ids):
            result = await completion(client, engine, rows[id], tokenizer, launch_id, index)
            if result["status"] == "ok" and first_success is None:
                first_success = time.perf_counter()
            samples.append(result)
        return samples, first_success


@LIFECYCLE
def serve(engine, prefix_cache=True, max_sequences=64, fraction=None):
    fraction = CONFIG.get("gpu_memory_fraction_overrides",{}).get(engine,CONFIG["gpu_memory_fraction"]) if fraction is None else fraction
    stop()
    baseline = sample()["memory_used_mib"]
    if baseline > 700:
        raise RuntimeError(f"GPU busy before launch: {baseline:.0f} MiB allocated; lab will not terminate unrelated workloads")
    write_json(RESULTS/"idle-gpu.json",sample())
    ensure_network()
    entry, flags = engine_flags(engine, prefix_cache, max_sequences, fraction)
    locked = read_json(LOCK)
    launch_id = datetime.now(timezone.utc).strftime(f"{engine}-%Y%m%dT%H%M%S%f")
    state = {"engine": engine, "launch_id": launch_id, "prefix_cache": prefix_cache, "max_sequences": max_sequences,
             "memory_fraction": fraction, "baseline_gpu_mib": baseline, "launch_flags": flags, "image": locked[engine]["image"]}
    write_json(ACTIVE, state)
    started = time.perf_counter()
    try:
        docker("run", "-d", "--name", f"llmlab-{engine}", "--gpus", "all", "--ipc=host", "--network", NETWORK,
               "-p", f"127.0.0.1:{PORTS[engine]}:8000", "--mount", f"type=bind,source={ROOT / 'models' / 'merged'},target=/model,readonly",
               "-e", "HF_HUB_OFFLINE=1", "-e", "TRANSFORMERS_OFFLINE=1", "--entrypoint", entry, locked[engine]["image"], *flags, timeout=120)
        deadline = time.monotonic()+300
        with httpx.Client(timeout=3, trust_env=False) as client:
            while time.monotonic() < deadline:
                try:
                    if client.get(f"http://127.0.0.1:{PORTS[engine]}/health").status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                status = docker("inspect", f"llmlab-{engine}", "--format", "{{.State.Status}}", check=False)
                if status["stdout"].strip() in ("exited", "dead"):
                    raise RuntimeError(f"{engine} server exited before health check")
                time.sleep(2)
            else:
                raise TimeoutError(f"{engine} failed health check within 300 seconds")
        samples, first = asyncio.run(smoke(engine, launch_id))
        state["cold_start_seconds"] = first-started if first else None
        logfile = docker("logs", f"llmlab-{engine}", check=False)
        log = logfile["stdout"] + "\n" + logfile["stderr"]
        state["kv_cache_tokens"], state["kv_cache_log_line"] = capacity(log)
        state["status"] = "completed" if all(item["status"] == "ok" for item in samples) else "smoke_failed"
        state["smoke"] = samples
        write_json(RESULTS / "launches" / f"{launch_id}.json", state)
        write_json(ACTIVE, state)
        with httpx.Client(timeout=10, trust_env=False) as client:
            metrics = client.get(f"http://127.0.0.1:{PORTS[engine]}/metrics")
            metrics.raise_for_status()
            (RESULTS / f"{engine}-metrics.txt").write_text(metrics.text, encoding="utf-8")
        if state["status"] != "completed":
            raise RuntimeError(f"{engine} smoke requests failed: {samples[0]['error']}")
        print(f"{engine} ready; cold start={state['cold_start_seconds']:.2f}s; KV tokens={state['kv_cache_tokens']}", flush=True)
        return state
    except Exception as exc:
        state.update(status="failed", error=str(exc))
        log_result = docker("logs", f"llmlab-{engine}", check=False)
        if log_result["returncode"] == 0:
            lines = (log_result["stdout"] + "\n" + log_result["stderr"]).splitlines()
            state["error_log_excerpt"] = [line for line in lines if "ValueError:" in line or "OutOfMemoryError" in line or "RuntimeError:" in line][-8:]
        write_json(RESULTS / "launches" / f"{launch_id}.json", state)
        stop()
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("discover", "serve", "stop"))
    parser.add_argument("--engine", choices=ENGINES, default="vllm")
    parser.add_argument("--no-prefix-cache", action="store_true")
    parser.add_argument("--max-sequences", type=int, default=CONFIG["max_sequences"])
    parser.add_argument("--memory-fraction", type=float)
    args = parser.parse_args()
    if args.action == "discover": discover()
    elif args.action == "stop": stop()
    else: serve(args.engine, not args.no_prefix_cache, args.max_sequences, args.memory_fraction)


if __name__ == "__main__": main()
