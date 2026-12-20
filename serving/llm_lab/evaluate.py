import argparse
import asyncio
import json
from datetime import datetime, timezone

import httpx

from eval.exec_accuracy import score, normalized
from .common import ROOT, RESULTS, RAW, ENGINES, path, read_json, read_jsonl, write_json
from .client import completion, load_tokenizer
from .engines import serve, stop
from .telemetry import ClientMetrics
from .observability import discover_live, validate_panels, annotate


async def evaluate_engine(engine, metrics):
    prompts={row["id"]:row for row in read_jsonl(ROOT/"data/prompts.jsonl")}
    ids=read_json(ROOT/"data/eval_ids.json")
    launch=await asyncio.to_thread(serve,engine)
    discover_live(engine)
    run_id=f"quality-{engine}-{launch['launch_id']}"
    RAW.mkdir(exist_ok=True)
    output=RAW/f"{run_id}.jsonl"
    tokenizer=load_tokenizer();results=[]
    start_annotation=annotate(engine,run_id,"start",1,"quality")
    try:
        async with httpx.AsyncClient(timeout=None,trust_env=False) as client:
            with output.open("w",encoding="utf-8") as stream:
                for index,id in enumerate(ids):
                    row=prompts[id]
                    metrics.running.labels(engine).inc()
                    result=await completion(client,engine,row,tokenizer,run_id,index)
                    metrics.running.labels(engine).dec();metrics.record(result)
                    rating=score(path("spider_dir")/row["database"],row["gold_sql"],result["output"],result["status"])
                    result.update(rating,gold_sql=row["gold_sql"])
                    stream.write(json.dumps(result,ensure_ascii=False)+"\n");stream.flush();results.append(result)
        valid=[row for row in results if row["execution_accuracy"] is not None]
        summary={"engine":engine,"run_id":run_id,"examples":len(results),"scorable":len(valid),"correct":sum(row["execution_accuracy"] for row in valid),"execution_accuracy":sum(row["execution_accuracy"] for row in valid)/len(valid) if valid else None,
                 "invalid_sql_rate":sum(row["invalid_sql"] for row in results)/len(results),"timeout_rate":sum(row["timeout"] for row in results)/len(results),"request_error_rate":sum(row["request_error"] for row in results)/len(results),"raw":str(output.relative_to(ROOT)),"annotation_start":start_annotation,"annotation_end":annotate(engine,run_id,"end",1,"quality")}
        summary["launch_id"]=launch["launch_id"]
        summary["memory_fraction"]=launch["memory_fraction"]
        summary["kv_cache_tokens"]=launch["kv_cache_tokens"]
        write_json(RESULTS/f"{run_id}.json",summary)
        write_json(RESULTS/f"quality-{engine}.json",summary)
        await asyncio.sleep(5)
        validate_panels(engine)
        print(summary,flush=True)
        return summary
    finally:stop()


def agreement():
    paths=[RESULTS/f"quality-{e}.json" for e in ENGINES]
    if not all(p.exists() for p in paths):return None
    inputs=[ROOT/read_json(p)["raw"] for p in paths]
    if not all(p.exists() for p in inputs):return None
    a,b=[{r["example_id"]:r for r in read_jsonl(p)} for p in inputs]
    pairs=[(a[key],b[key]) for key in a.keys()&b.keys() if a[key]["status"]=="ok" and b[key]["status"]=="ok"]
    result={"paired_successes":len(pairs),"exact_output_agreement":sum(x["output"]==y["output"] for x,y in pairs)/len(pairs) if pairs else None,
            "normalized_sql_agreement":sum(normalized(x["output"])==normalized(y["output"]) for x,y in pairs)/len(pairs) if pairs else None,
            "disagreements":[{"id":x["example_id"],"vllm":x["output"],"sglang":y["output"]} for x,y in pairs if x["output"]!=y["output"]]}
    write_json(RESULTS/"quality-agreement.json",result);return result


async def run(engines):
    metrics=ClientMetrics()
    try:
        for engine in engines:
            try:await evaluate_engine(engine,metrics)
            except Exception as exc:
                write_json(RESULTS/f"quality-{engine}-failure.json",{"engine":engine,"error":str(exc),"utc":datetime.now(timezone.utc).isoformat()})
                print(f"Quality run failed for {engine}: {exc}",flush=True)
        agreement()
    finally:metrics.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("engine",choices=(*ENGINES,"both"));args=parser.parse_args();asyncio.run(run(ENGINES if args.engine=="both" else (args.engine,)))
