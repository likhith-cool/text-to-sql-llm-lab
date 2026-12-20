"""The same streaming, token-ID OpenAI completions client for both engines."""
import asyncio
import json
import time
from datetime import datetime, timezone
from functools import lru_cache

import httpx

from .common import CONFIG, PORTS, ROOT, RESULTS, read_json


@lru_cache(maxsize=1)
def prepared_prompts():
    return read_json(RESULTS / "prompts.json")


def request_payload(row):
    prepared = prepared_prompts()
    return {"model": "sql-3b", "prompt": row["prompt_ids"], "temperature": 0.0, "top_p": 1.0,
            "max_tokens": prepared["max_tokens"], "stop": prepared["stop_text"], "seed": CONFIG["seed"],
            "n": 1, "frequency_penalty": 0.0, "presence_penalty": 0.0, "stream": True,
            "stream_options": {"include_usage": True}}


async def completion(client, engine, row, tokenizer, run_id, request_id, warmup=False):
    started = time.perf_counter()
    wall = datetime.now(timezone.utc).isoformat()
    first = None
    chunks = []
    parts = []
    usage = None
    finish_reason = None
    status = "ok"
    error = None
    http_status = None
    try:
        async with asyncio.timeout(CONFIG["timeout_seconds"]):
            async with client.stream("POST", f"http://127.0.0.1:{PORTS[engine]}/v1/completions", json=request_payload(row)) as response:
                http_status = response.status_code
                if response.status_code != 200:
                    status = "http_error"
                    error = (await response.aread()).decode(errors="replace")[:1500]
                else:
                    saw_done = False
                    async for line in response.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        value = line[5:].strip()
                        if value == "[DONE]":
                            saw_done = True
                            break
                        event = json.loads(value)
                        if event.get("error"):
                            status, error = "stream_error", str(event["error"])
                            break
                        if event.get("usage"):
                            usage = event["usage"]
                        for choice in event.get("choices", []):
                            text = choice.get("text", "")
                            if choice.get("finish_reason"):
                                finish_reason = choice["finish_reason"]
                            if text:
                                elapsed = time.perf_counter()-started
                                if first is None:
                                    first = elapsed
                                chunks.append(elapsed)
                                parts.append(text)
                    if not saw_done and status == "ok":
                        status, error = "aborted", "SSE stream ended before [DONE]"
    except (TimeoutError, httpx.TimeoutException) as exc:
        status, error = "timeout", str(exc)
    except (httpx.HTTPError, ValueError) as exc:
        status, error = "client_error", str(exc)
    finished = time.perf_counter()-started
    text = "".join(parts)
    output_tokens = usage.get("completion_tokens") if usage else None
    input_tokens = usage.get("prompt_tokens") if usage else None
    token_count_source = "usage"
    if output_tokens is None:
        output_tokens = len(tokenizer.encode(text, add_special_tokens=False))
        token_count_source = "tokenizer_fallback"
    if input_tokens is None:
        input_tokens = row["prompt_tokens"]
    if status == "ok" and input_tokens != row["prompt_tokens"]:
        status, error = "prompt_token_mismatch", f"Server counted {input_tokens}; expected {row['prompt_tokens']}"
    return {"run_id": run_id, "engine": engine, "request_id": request_id, "example_id": row["id"], "db_id": row["db_id"], "warmup": warmup,
            "sent_utc": wall, "sent_monotonic": started, "first_token_seconds": first, "chunk_arrivals_seconds": chunks,
            "finish_seconds": finished, "finish_monotonic": started+finished, "input_tokens": input_tokens, "output_tokens": output_tokens,
            "token_count_source": token_count_source, "status": status, "http_status": http_status, "error": error,
            "finish_reason": finish_reason, "output": text, "tpot_seconds": (finished-first)/(output_tokens-1) if first is not None and output_tokens > 1 else None}


def load_tokenizer():
    from tokenizers import Tokenizer
    return LocalTokenizer(Tokenizer.from_file(str(ROOT / "models" / "merged" / "tokenizer.json")))


class LocalTokenizer:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def encode(self, text, add_special_tokens=False):
        return self.tokenizer.encode(text, add_special_tokens=add_special_tokens).ids
