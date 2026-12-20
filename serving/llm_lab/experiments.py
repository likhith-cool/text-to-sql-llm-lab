"""Full ABBA sweep; resume only completed, identically configured runs."""
import argparse
import asyncio
import time

from bench.loadgen import run_level
from .common import ROOT, RESULTS, RAW, CONFIG, read_json, write_json, fingerprint
from .engines import serve, stop
from .telemetry import ClientMetrics
from .observability import discover_live, validate_panels


LEVELS=(1,2,4,8,16,32,64)
# ABBA has two passes per engine; the inner two repetitions are assigned to the
# second pass. Exactly three measured repetitions per engine/config/level.
PASSES=(("vllm",(1,)),("sglang",(1,)),("sglang",(2,3)),("vllm",(2,3)))


def configurations():
    return [("E1","W1",True,64,LEVELS),("E2","W1",False,64,LEVELS),("E2","W2",True,64,LEVELS),("E2","W2",False,64,LEVELS),("E3","W1",True,16,(64,)),("E3","W1",True,128,(64,))]


async def run(quick=False, smoke_only=False, only_engine=None):
    """Quick runs are explicitly labeled and excluded from the prescribed full sweep."""
    metrics=ClientMetrics(); failures=[]
    identity=fingerprint({"inputs":CONFIG,"model":read_json(RESULTS/"model.json"),"prompts":read_json(RESULTS/"prompts.json"),"images":read_json(ROOT/"images.lock.json")})
    def run_name(experiment,engine,workload,prefix,max_sequences,level,rep):
        return f"{'smoke' if quick else experiment}-{engine}-{workload}-prefix{int(prefix)}-seq{max_sequences}-c{level}-r{rep}-{identity[:8]}"
    def completed(id):
        file=RAW/f"{id}.summary.json"
        if not file.exists():return False
        row=read_json(file)
        return row.get("status")=="completed" and row.get("comparison_identity")==identity and (ROOT/row["raw"]).exists()
    try:
        for experiment,workload,prefix,max_sequences,levels in configurations():
            if smoke_only and experiment!="E1":continue
            if quick:levels=(1,2) if experiment!="E3" else (64,)
            passes=(("vllm",(1,)),("sglang",(1,))) if smoke_only else PASSES
            for engine,repetitions in passes:
                if only_engine and engine!=only_engine:continue
                run_ids=[run_name(experiment,engine,workload,prefix,max_sequences,level,rep) for level in levels for rep in repetitions]
                if all(completed(id) for id in run_ids):continue
                try:
                    launch=await asyncio.to_thread(serve,engine,prefix,max_sequences)
                    discover_live(engine)
                    for level in levels:
                        for rep in repetitions:
                            id=run_name(experiment,engine,workload,prefix,max_sequences,level,rep)
                            summary=RAW/f"{id}.summary.json"
                            if completed(id):continue
                            result=await run_level(engine,workload,level,rep,id,metrics,warmup=2 if quick else 20,measured=5 if quick else None,launch=launch)
                            result.update(experiment=experiment,profile="smoke" if quick else "full",prefix_cache=prefix,max_sequences=max_sequences,comparison_identity=identity)
                            write_json(summary,result)
                        await asyncio.sleep(1 if quick else 30)
                    validate_panels(engine)
                except Exception as exc:
                    failures.append({"experiment":experiment,"workload":workload,"prefix_cache":prefix,"max_sequences":max_sequences,"engine":engine,"error":str(exc)})
                    write_json(RESULTS/"benchmark-failures.json",failures)
                    print("Benchmark failure:",exc,flush=True)
                finally:stop()
    finally:metrics.close()
    write_json(RESULTS/"benchmark-failures.json",failures)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--quick",action="store_true");p.add_argument("--smoke-only",action="store_true");p.add_argument("--only-engine",choices=("vllm","sglang","both"),default="both");args=p.parse_args()
    if args.only_engine!="both" and not args.smoke_only:p.error("Single-engine selection is reserved for diagnostic smoke runs")
    asyncio.run(run(args.quick or args.smoke_only,args.smoke_only,None if args.only_engine=="both" else args.only_engine))
