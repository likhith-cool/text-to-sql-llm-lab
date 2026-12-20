"""Provision the dashboard and map only metric families seen in live engine scrapes."""
import argparse
import json
import os
import re
import time

import httpx
import yaml
from prometheus_client.parser import text_string_to_metric_families

from .common import ROOT, RESULTS, PORTS, docker, read_json, write_json
from .engines import LOCK, ensure_network

OBS = ROOT / "observability"
PROM = "http://127.0.0.1:9090"
GRAFANA = "http://127.0.0.1:3000"
def grafana_credentials():
    values = {}
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.lstrip().startswith("#"):
                key, separator, value = line.partition("=")
                if separator:
                    values[key.strip()] = value.strip().strip('"').strip("'")
    user = os.environ.get("GRAFANA_ADMIN_USER", values.get("GRAFANA_ADMIN_USER", "admin"))
    password = os.environ.get("GRAFANA_ADMIN_PASSWORD", values.get("GRAFANA_ADMIN_PASSWORD"))
    if not password or password == "replace-with-your-own-password":
        raise RuntimeError("Create serving/.env from .env.example and set GRAFANA_ADMIN_PASSWORD.")
    return user, password

# Candidate names from the official metrics documentation. Activation requires
# actual samples in the engine's /metrics response and the proper metric type.
NATIVE = {
    "running": ["vllm:num_requests_running", "sglang:num_running_reqs", "sglang:num_running_requests"],
    "waiting": ["vllm:num_requests_waiting", "sglang:num_queue_reqs", "sglang:num_waiting_reqs"],
    "prompt_tokens": ["vllm:prompt_tokens_total", "sglang:prompt_tokens_total", "sglang:prompt_tokens"],
    "generated_tokens": ["vllm:generation_tokens_total", "sglang:generation_tokens_total", "sglang:generated_tokens_total"],
    "kv_fraction": ["vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc", "sglang:token_usage", "sglang:kv_cache_usage"],
    "ttft": ["vllm:time_to_first_token_seconds_bucket", "sglang:time_to_first_token_seconds_bucket"],
    "itl": ["vllm:inter_token_latency_seconds_bucket", "vllm:time_per_output_token_seconds_bucket", "sglang:inter_token_latency_seconds_bucket", "sglang:time_per_output_token_seconds_bucket"],
    "e2e": ["vllm:e2e_request_latency_seconds_bucket", "sglang:e2e_request_latency_seconds_bucket"],
    "prefix_hits": ["vllm:prefix_cache_hits_total", "sglang:cached_tokens_total", "sglang:cache_hit_tokens_total"],
    "prefix_queries": ["vllm:prefix_cache_queries_total", "sglang:prompt_tokens_total", "sglang:cache_query_tokens_total"],
    "prefix_hit_fraction": ["sglang:cache_hit_rate", "sglang:prefix_cache_hit_rate"],
}


def discover_live(engine):
    with httpx.Client(trust_env=False, timeout=15) as client:
        response = client.get(f"http://127.0.0.1:{PORTS[engine]}/metrics")
        response.raise_for_status()
    text = response.text
    (RESULTS / f"{engine}-metrics.txt").write_text(text, encoding="utf-8")
    samples = {sample.name for family in text_string_to_metric_families(text) for sample in family.samples}
    map_path = RESULTS / "metric-map.json"
    mapping = read_json(map_path) if map_path.exists() else {}
    selected = {key: next((candidate for candidate in candidates if candidate.startswith(engine+":") and candidate in samples), None) for key, candidates in NATIVE.items()}
    mapping[engine] = {"native": selected, "discovered_names": sorted(samples)}
    write_json(map_path, mapping)
    rules = []
    for label, entry in mapping.items():
        native = entry["native"]
        def record(name, expr): rules.append({"record": "llmlab:"+name, "expr": expr, "labels": {"engine": label}})
        selector = '{engine="'+label+'"}'
        for key in ("running", "waiting", "kv_fraction"):
            if native.get(key): record(key, f"sum({native[key]}{selector})")
        for key, fallback in [("prompt_tokens","llmlab_client_prompt_tokens_total"),("generated_tokens","llmlab_client_generated_tokens_total")]:
            source = native[key] or fallback
            record(key+"_per_second", f"sum(rate({source}{selector}[30s]))")
        for key, fallback in [("ttft","llmlab_client_ttft_seconds_bucket"),("itl","llmlab_client_chunk_interval_seconds_bucket"),("e2e","llmlab_client_e2e_seconds_bucket")]:
            source = native[key] or fallback
            record(key+"_seconds_bucket", f"sum by (le) (rate({source}{selector}[30s]))")
        if native["prefix_hit_fraction"]:
            record("prefix_hit_fraction", f"avg({native['prefix_hit_fraction']}{selector})")
        elif native["prefix_hits"] and native["prefix_queries"]:
            record("prefix_hit_fraction", f"sum(rate({native['prefix_hits']}{selector}[30s])) / sum(rate({native['prefix_queries']}{selector}[30s]))")
    (OBS / "rules" / "unified.yml").write_text(yaml.safe_dump({"groups":[{"name":"llmlab-native", "rules":rules}]},sort_keys=False),encoding="utf-8")
    with httpx.Client(trust_env=False, timeout=15) as client:
        response=client.post(PROM+"/-/reload");response.raise_for_status()
    return selected


def panels():
    label='{engine=~"$engine"}'
    def quant(metric, value): return f'histogram_quantile({value}, sum by (engine, le) (llmlab:{metric}_seconds_bucket{label}))'
    return [
        ("Requests/s", f'sum by (engine) (rate(llmlab_client_requests_total{label}[30s]))'),
        ("Running requests", f'llmlab:running{label}'), ("Waiting requests", f'llmlab:waiting{label}'),
        ("Prompt tokens/s", f'llmlab:prompt_tokens_per_second{label}'), ("Generated tokens/s", f'llmlab:generated_tokens_per_second{label}'),
        *[(f"TTFT p{int(q*100)} (s)",quant("ttft",q)) for q in (.5,.95,.99)],
        *[(f"ITL p{int(q*100)} (s)",quant("itl",q)) for q in (.5,.95)],
        *[(f"E2E p{int(q*100)} (s)",quant("e2e",q)) for q in (.5,.95,.99)],
        ("KV cache usage %", f'100 * llmlab:kv_fraction{label}'), ("Prefix cache hit rate %",f'100 * llmlab:prefix_hit_fraction{label}'),
        ("GPU utilization %", f'llmlab_gpu_gpu_utilization_percent{label}'), ("GPU memory MiB",f'llmlab_gpu_memory_used_mib{label}'),
        ("GPU power W",f'llmlab_gpu_power_watts{label}'), ("GPU temperature °C",f'llmlab_gpu_temperature_c{label}'),
        ("GPU SM clock MHz",f'llmlab_gpu_sm_clock_mhz{label}'), ("Thermal throttling",f'llmlab_gpu_thermal_throttling{label}'),
        ("Failed requests/s",'sum by (engine, status) (rate(llmlab_client_requests_total{engine=~"$engine",status!="ok"}[30s]))'),
    ]


def dashboard():
    dashboard_panels=[]
    rows={0:"Traffic",5:"Latency",13:"Cache",15:"GPU",21:"Errors"}
    y=0;x=0
    for index,(title,expression) in enumerate(panels()):
        if index in rows:
            if x:y+=8;x=0
            dashboard_panels.append({"id":100+index,"type":"row","title":rows[index],"gridPos":{"x":0,"y":y,"w":24,"h":1},"collapsed":False});y+=1
        dashboard_panels.append({"id":index+1,"type":"timeseries","title":title,"datasource":{"type":"prometheus","uid":"llmlab-prometheus"},"targets":[{"expr":expression,"refId":"A","legendFormat":"{{engine}} {{status}}"}],"gridPos":{"x":x,"y":y,"w":8,"h":8}})
        x+=8
        if x==24:x=0;y+=8
    data={"uid":"llm-serving-lab","title":"LLM Serving Lab","schemaVersion":39,"refresh":"5s","time":{"from":"now-30m","to":"now"},"templating":{"list":[{"name":"engine","type":"custom","query":"vllm,sglang","multi":True,"includeAll":True,"current":{"text":"All","value":"$__all"}}]},"panels":dashboard_panels}
    write_json(OBS/"dashboards"/"llm-serving-lab.json",data)
    write_json(RESULTS/"observability"/"dashboard-export.json",data)


def up():
    grafana_credentials()
    ensure_network(); dashboard()
    locked=read_json(LOCK)
    (OBS/".env").write_text(f"PROMETHEUS_IMAGE={locked['prometheus']['image']}\nGRAFANA_IMAGE={locked['grafana']['image']}\nEXPORTER_IMAGE={locked['exporter-base']['image']}\n",encoding="utf-8")
    docker("compose","--env-file",str(ROOT/".env"),"--env-file",str(OBS/".env"),"-f",str(OBS/"docker-compose.yml"),"--project-name","llmlab-obs","up","-d","--build",timeout=1200)
    with httpx.Client(trust_env=False,timeout=3) as client:
        for url in (PROM+"/-/ready",GRAFANA+"/api/health"):
            for _ in range(60):
                try:
                    if client.get(url).status_code==200: break
                except httpx.HTTPError:pass
                time.sleep(2)
            else:raise TimeoutError(f"Observability endpoint unavailable: {url}")


def annotate(engine, run_id, event, concurrency, workload):
    with httpx.Client(trust_env=False,timeout=5) as client:
        try:
            response=client.post(GRAFANA+"/api/annotations",auth=grafana_credentials(),json={"dashboardUID":"llm-serving-lab","time":int(time.time()*1000),"tags":[engine,run_id,workload,event],"text":f"{event} {engine} {run_id} c={concurrency} {workload}"});response.raise_for_status()
            return {"status":"ok","response":response.json()}
        except httpx.HTTPError as exc:return {"status":"failed","error":str(exc)}


def validate_panels(engine):
    results=[]
    with httpx.Client(trust_env=False,timeout=10) as client:
        for title,expression in panels():
            actual=expression.replace("$engine",engine)
            response=client.get(PROM+"/api/v1/query",params={"query":actual});response.raise_for_status()
            data=response.json(); series=data.get("data",{}).get("result",[])
            results.append({"panel":title,"expression":actual,"has_data":any(item.get("value",[0,"NaN"])[1] not in {"NaN","+Inf","-Inf"} for item in series),"response":data})
    write_json(RESULTS/"observability"/f"{engine}-panel-validation.json",results)
    with httpx.Client(trust_env=False,timeout=10) as client:
        response=client.get(GRAFANA+"/api/dashboards/uid/llm-serving-lab",auth=grafana_credentials())
        response.raise_for_status()
        write_json(RESULTS/"observability"/"grafana-live-export.json",response.json())
    print(engine,"empty panels:",[item["panel"] for item in results if not item["has_data"]])
    return results


def main():
    parser=argparse.ArgumentParser();parser.add_argument("action",choices=("up","discover","validate"));parser.add_argument("--engine",choices=("vllm","sglang"),default="vllm");args=parser.parse_args()
    if args.action=="up":up()
    elif args.action=="discover":discover_live(args.engine)
    else:validate_panels(args.engine)


if __name__=="__main__":main()
