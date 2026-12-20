import asyncio
import json
import random
import statistics
import time
from collections import defaultdict
from datetime import datetime, timezone

import httpx

from llm_lab.client import completion, load_tokenizer
from llm_lab.common import ROOT, RAW, RESULTS, CONFIG, PORTS, read_jsonl, write_json
from llm_lab.gpu import serving_sample as sample
from llm_lab.observability import annotate
from prometheus_client.parser import text_string_to_metric_families
from llm_lab.common import read_json


def native_values(text, mapping):
    values = defaultdict(list)
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            values[sample.name].append(sample.value)
    return {key: sum(values[name]) for key, name in mapping.items() if name in values and key in {"prefix_hits", "prefix_queries", "prefix_hit_fraction", "kv_fraction"}}


def workload_order(prompts, workload, count, seed):
    rng=random.Random(seed);order=[]
    while len(order)<count:
        if workload=="W1":
            batch=list(prompts);rng.shuffle(batch);order.extend(batch)
        else:
            groups=defaultdict(list)
            for row in prompts:groups[row["db_id"]].append(row)
            keys=list(groups);rng.shuffle(keys)
            for key in keys:
                rng.shuffle(groups[key]);order.extend(groups[key])
    return order[:count]


def percentile(values,q):
    if not values:return None
    values=sorted(values);position=(len(values)-1)*q;lower=int(position);upper=min(lower+1,len(values)-1)
    return values[lower]+(values[upper]-values[lower])*(position-lower)


def summarize(rows, elapsed, gpu_samples):
    ok=[row for row in rows if row["status"]=="ok"]
    result={"measured_requests":len(rows),"successful_requests":len(ok),"duration_seconds":elapsed,
            "requests_per_second":len(ok)/elapsed if elapsed else None,
            "output_tokens_per_second":sum(row["output_tokens"] for row in ok)/elapsed if elapsed else None,
            "error_rate":1-len(ok)/len(rows) if rows else None,
            "peak_vram_mib":max(s["memory_used_mib"] for s in gpu_samples) if gpu_samples else None,
            "peak_temperature_c":max((s["temperature_c"] for s in gpu_samples if s["temperature_c"] is not None),default=None),
            "thermal_throttled":any(s["thermal_throttling"] for s in gpu_samples if s["thermal_throttling"] is not None) if any(s["thermal_throttling"] is not None for s in gpu_samples) else None,
            "mean_sm_clock_mhz":statistics.mean([s["sm_clock_mhz"] for s in gpu_samples if s["sm_clock_mhz"] is not None]) if any(s["sm_clock_mhz"] is not None for s in gpu_samples) else None}
    for name,key in (("ttft","first_token_seconds"),("tpot","tpot_seconds"),("e2e","finish_seconds")):
        values=[row[key]*1000 for row in ok if row[key] is not None]
        for q in (.5,.95,.99):result[f"{name}_p{int(q*100)}_ms"]=percentile(values,q)
    return result


async def run_level(engine, workload, concurrency, repetition, run_id, metrics, *, warmup=20, measured=None, launch=None):
    prompts=read_jsonl(ROOT/"data/prompts.jsonl");tokenizer=load_tokenizer()
    measured=max(200,20*concurrency) if measured is None else measured
    seed=CONFIG["seed"]+1000*repetition+concurrency+(100000 if workload=="W2" else 0)
    order=workload_order(prompts,workload,warmup+measured,seed)
    RAW.mkdir(parents=True,exist_ok=True)
    raw_path=RAW/f"{run_id}.jsonl";meta=RAW/f"{run_id}.summary.json";gpu_path=RAW/f"{run_id}.gpu.jsonl"
    results=[];gpu_samples=[];native_samples=[];done=asyncio.Event()
    mapping=read_json(RESULTS/"metric-map.json")[engine]["native"]
    async def sample_gpu():
        async with httpx.AsyncClient(timeout=2,trust_env=False) as monitor:
            while not done.is_set():
                gpu_samples.append(await asyncio.to_thread(sample))
                try:
                    response=await monitor.get(f"http://127.0.0.1:{PORTS[engine]}/metrics")
                    response.raise_for_status()
                    native_samples.append({"utc":datetime.now(timezone.utc).isoformat(),**native_values(response.text,mapping)})
                except httpx.HTTPError:pass
                try:await asyncio.wait_for(done.wait(),timeout=1)
                except TimeoutError:pass
    async def batch(client, sequence, is_warmup, stream):
        # Workers fetch the next prompt only after finishing the current request.
        pending=iter(enumerate(sequence))
        async def worker():
            for index,row in pending:
                metrics.running.labels(engine).inc()
                try:result=await completion(client,engine,row,tokenizer,run_id,index,is_warmup)
                finally:metrics.running.labels(engine).dec()
                metrics.record(result)
                stream.write(json.dumps(result,ensure_ascii=False)+"\n");stream.flush()
                if not is_warmup:results.append(result)
        await asyncio.gather(*(worker() for _ in range(min(concurrency,len(sequence)))))
    annotation=annotate(engine,run_id,"start",concurrency,workload)
    async with httpx.AsyncClient(timeout=None,trust_env=False,limits=httpx.Limits(max_connections=concurrency,max_keepalive_connections=concurrency)) as client:
        with raw_path.open("w",encoding="utf-8") as stream:
            await batch(client,order[:warmup],True,stream)
            before=await client.get(f"http://127.0.0.1:{PORTS[engine]}/metrics",timeout=10)
            (RAW/f"{run_id}.metrics-before.txt").write_text(before.text,encoding="utf-8")
            task=asyncio.create_task(sample_gpu());started=time.perf_counter()
            try:await batch(client,order[warmup:],False,stream)
            finally:
                elapsed=time.perf_counter()-started
                done.set();await task
            after=await client.get(f"http://127.0.0.1:{PORTS[engine]}/metrics",timeout=10)
            (RAW/f"{run_id}.metrics-after.txt").write_text(after.text,encoding="utf-8")
    with gpu_path.open("w",encoding="utf-8") as stream:
        for value in gpu_samples:stream.write(json.dumps(value)+"\n")
    write_json(RAW/f"{run_id}.native.json",native_samples)
    begin,end=native_values(before.text,mapping),native_values(after.text,mapping)
    hits=end.get("prefix_hits",0)-begin.get("prefix_hits",0)
    queries=end.get("prefix_queries",0)-begin.get("prefix_queries",0)
    hit_rate=hits/queries if queries>0 else None
    method="counter_delta" if hit_rate is not None else None
    if hit_rate is None:
        gauges=[x["prefix_hit_fraction"] for x in native_samples if "prefix_hit_fraction" in x]
        hit_rate=statistics.mean(gauges) if gauges else None
        method="mean_sampled_native_gauge" if gauges else None
    result={"run_id":run_id,"engine":engine,"workload":workload,"concurrency":concurrency,"repetition":repetition,"warmup_requests":warmup,"expected_measured":measured,"seed":seed,"launch":launch,"raw":str(raw_path.relative_to(ROOT)),"gpu_samples":str(gpu_path.relative_to(ROOT)),"annotation_start":annotation,"annotation_end":annotate(engine,run_id,"end",concurrency,workload),"status":"completed" if len(results)==measured else "incomplete",**summarize(results,elapsed,gpu_samples)}
    result.update(prefix_hit_fraction=hit_rate,prefix_measurement=method,peak_kv_fraction=max((x["kv_fraction"] for x in native_samples if "kv_fraction" in x),default=None))
    write_json(meta,result)
    print(f"{run_id}: {result['successful_requests']}/{measured}, {result['output_tokens_per_second']:.1f} tokens/s, TTFT p95={result['ttft_p95_ms']} ms",flush=True)
    return result
