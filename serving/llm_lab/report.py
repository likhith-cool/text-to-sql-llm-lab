"""Generate the report exclusively from saved measurements and launch evidence."""
import csv
import statistics
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .common import ROOT, RESULTS, RAW, ENGINES, CONFIG, read_json, read_jsonl, write_json, fingerprint
from bench.loadgen import summarize
from .experiments import configurations


def table(headers, rows):
    def cell(value):
        return str(value).replace("|", "\\|").replace("\n", " ")
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"]*len(headers)) + " |", *["| " + " | ".join(map(cell, row)) + " |" for row in rows]])


def optional(path, default=None):
    return read_json(path) if path.exists() else default


def fmt(value, scale=1, suffix=""):
    return "Not measured" if value is None else f"{value*scale:.2f}{suffix}"


METRICS = [("output_tokens_per_second","Output tok/s",True,1),("requests_per_second","Req/s",True,1),("ttft_p50_ms","TTFT p50 ms",False,1),("ttft_p95_ms","TTFT p95 ms",False,1),("tpot_p50_ms","TPOT p50 ms",False,1),("tpot_p95_ms","TPOT p95 ms",False,1),("e2e_p95_ms","E2E p95 ms",False,1),("error_rate","Error %",False,100),("peak_vram_mib","Peak MiB",False,1)]


def values(rows, key):
    return [r[key] for r in rows if r.get(key) is not None]


def median(rows, key):
    entries=values(rows,key)
    return statistics.median(entries) if entries else None


def spread(rows, key, scale=1):
    entries=values(rows,key)
    if not entries:return "Not measured"
    return f"{statistics.median(entries)*scale:.2f} [{min(entries)*scale:.2f}–{max(entries)*scale:.2f}]"


def grouped(runs):
    groups=defaultdict(list)
    for row in runs:
        groups[(row["engine"],row["workload"],row["prefix_cache"],row["max_sequences"],row["concurrency"])].append(row)
    return groups


def baseline(groups, engine, level):
    return groups[(engine,"W1",True,64,level)]


def difference(after,before):
    return (after/before-1)*100 if after is not None and before not in (None,0) else None


def chart(groups, directory, launches, profile="full"):
    directory.mkdir(parents=True,exist_ok=True)
    colors={"vllm":"#1565c0","sglang":"#d97706"}
    charts=[]
    def save(fig,name):
        if profile=="smoke":
            fig.suptitle("Diagnostic smoke measurements · one repetition per level",fontsize=10)
            name="smoke-"+name
        fig.tight_layout();fig.savefig(directory/name,dpi=160);plt.close(fig);charts.append(name)
    for key,label,name in [("output_tokens_per_second","Output tokens/s","throughput.png"),("ttft_p95_ms","TTFT p95 (ms)","ttft.png"),("tpot_p95_ms","TPOT p95 (ms)","tpot.png"),("e2e_p95_ms","E2E p95 (ms)","latency-throughput.png"),("peak_vram_mib","Peak VRAM (MiB)","vram.png")]:
        fig,ax=plt.subplots(figsize=(8,4.5));plotted=False
        for engine in ENGINES:
            points=[]
            for c in (1,2,4,8,16,32,64):
                rows=baseline(groups,engine,c);data=values(rows,key)
                x=median(rows,"output_tokens_per_second") if name=="latency-throughput.png" else c
                if data and x is not None:points.append((x,statistics.median(data),min(data),max(data)))
            if points:
                x,y,lo,hi=zip(*points)
                ax.errorbar(x,y,yerr=[[v-l for v,l in zip(y,lo)],[h-v for v,h in zip(y,hi)]],marker="o",capsize=4,label=engine,color=colors[engine]);plotted=True
        if plotted:
            ax.set_xlabel("Output tokens/s" if name=="latency-throughput.png" else "Concurrency")
            if name!="latency-throughput.png":
                levels=[1,2] if profile=="smoke" else [1,2,4,8,16,32,64]
                ax.set_xscale("log",base=2);ax.set_xticks(levels,labels=levels)
            ax.set_ylabel(label);ax.grid(alpha=.25);ax.legend();save(fig,name)
        else:plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.5));labels=[];rates=[];errors_low=[];errors_high=[]
    for engine in ENGINES:
        for workload in ("W1","W2"):
            for c in (1,2,4,8,16,32,64):
                on=groups[(engine,workload,True,64,c)];off=groups[(engine,workload,False,64,c)]
                delta=difference(median(on,"output_tokens_per_second"),median(off,"output_tokens_per_second"))
                if delta is not None:
                    paired=[difference(a["output_tokens_per_second"],b["output_tokens_per_second"]) for a in on for b in off if a["repetition"]==b["repetition"] and b["output_tokens_per_second"]]
                    paired=[x for x in paired if x is not None]
                    labels.append(f"{engine} {workload} c{c}");rates.append(delta)
                    errors_low.append(delta-min([delta,*paired]));errors_high.append(max([delta,*paired])-delta)
    if labels:
        ax.barh(labels,rates,color="#1565c0",xerr=[errors_low,errors_high],capsize=3);ax.axvline(0,color="black",linewidth=.8);ax.set_xlabel("Prefix cache ON vs OFF throughput change (%)");save(fig,"prefix-cache.png")
    else:plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4.5));labels=[];amounts=[];lower=[];upper=[]
    for engine in ENGINES:
        data=[r["kv_cache_tokens"] for r in launches if r["engine"]==engine and r["status"]=="completed" and r.get("kv_cache_tokens") is not None and r["prefix_cache"] and r["max_sequences"]==64]
        if data:
            middle=statistics.median(data);labels.append(engine);amounts.append(middle);lower.append(middle-min(data));upper.append(max(data)-middle)
    if labels:
        ax.bar(labels,amounts,yerr=[lower,upper],color=[colors[e] for e in labels],capsize=4);ax.set_ylabel("KV capacity (tokens, server logs)");save(fig,"kv-cache-capacity.png")
    else:plt.close(fig)
    return charts


def main():
    env=optional(RESULTS/"env.json",{});model=optional(RESULTS/"model.json",{});prompts=optional(RESULTS/"prompts.json",{});lock=optional(ROOT/"images.lock.json",{})
    launches=[read_json(p) for p in sorted((RESULTS/"launches").glob("*.json"))]
    runs=[read_json(p) for p in RAW.glob("*.summary.json")]
    identity=fingerprint({"inputs":CONFIG,"model":model,"prompts":prompts,"images":lock})
    full=[r for r in runs if r.get("status")=="completed" and r.get("profile")=="full" and r.get("comparison_identity")==identity and (ROOT/r["raw"]).exists()]
    smoke=[r for r in runs if r.get("status")=="completed" and r.get("profile")=="smoke" and (ROOT/r["raw"]).exists()]
    groups=grouped(full);expected=sum(len(levels)*len(ENGINES)*3 for _,_,_,_,levels in configurations())
    sections=["# LLM Serving Lab — measured comparison",f"Model: `{CONFIG['base_model']}` with the selected Spider QLoRA adapter, merged {model.get('dtype','unknown')}.\n\nThe user reduced the experiment to the quality comparison and two short load tests. Completed diagnostic runs: **{len(smoke)}**. The optional full matrix has {len(full)}/{expected} measured repetitions. Raw evidence is in `results/raw/`, launches in `results/launches/`, and server logs in `results/logs/`."]
    import json
    docker_version=json.loads(env.get("docker_version",{}).get("stdout","{}") or "{}")
    sections += ["## T1. Environment and pinned versions",table(["Component","Observed"],[("Host",env.get("host_os","Unavailable")),("Linux kernel",docker_version.get("Server",{}).get("KernelVersion","Unavailable")),("Docker",docker_version.get("Server",{}).get("Version","Unavailable")),("GPU / driver / SM / VRAM",env.get("gpu",{}).get("stdout","Unavailable").strip()),("Python",env.get("python","Unavailable")),*( (k,f"{v.get('version',v.get('version_output','Unavailable'))} / {v['image']} / Torch {v.get('torch','—')} / CUDA {v.get('cuda','—')}") for k,v in lock.items())])]
    sections += ["## T2. Configuration parity",table(["Setting","vLLM","SGLang","Reason"],[("Weights",CONFIG["base_model"],CONFIG["base_model"],"Identical merged files; hashes in model.json"),("Dtype",model.get("dtype"),model.get("dtype"),"Same BF16/FP16"),("Context",prompts.get("context_length"),prompts.get("context_length"),"Observed prompt distribution and output budget"),("Sampling","Greedy, same seed and stop IDs","Greedy, same seed and stop IDs","Same SSE request payload"),("Memory fraction",CONFIG["gpu_memory_fraction"],CONFIG.get("gpu_memory_fraction_overrides",{}).get("sglang",CONFIG["gpu_memory_fraction"]),"vLLM total engine budget vs SGLang static allocations; semantics differ"),("Max sequences","64 / 16 / 128","64 / 16 / 128","Experiment settings"),("Prefix cache","Explicit enable/disable","Radix cache on or --disable-radix-cache","SGLang help advertises negative switch"),("CUDA graphs","Eager","Prefill/decode disabled","Reduce graph reservation on 8 GB"),("Chunked prefill",CONFIG["chunked_prefill_tokens"],CONFIG["chunked_prefill_tokens"],"Token budget"),("Scheduling","FCFS","FCFS","Same policy")]),"Actual launch flags (each invocation is retained):",table(["Engine","Launch","Status","Flags"],[(r["engine"],r["launch_id"],r["status"]," ".join(r["launch_flags"])) for r in launches])]
    sections.append("vLLM's initial extensible KV-cache warmup failed with zero available blocks. Disabling the allocator exposed the 6.75/7.93 GiB free-memory check. SGLang then rejected 0.84 and reported a minimum fraction of 0.8606. The diagnostic comparison uses the demonstrated viable fractions, 0.84 for vLLM and 0.94 for SGLang, with a matched 15,824-token fixed KV budget derived from the measured SGLang auto allocation. vLLM's `--kv-cache-memory-bytes` overrides cache sizing and SGLang's `--max-total-tokens` caps its pool. The nominal fraction requirement could not be met, so the timing results are exploratory and the difference is explicit.")
    quality=[optional(RESULTS/f"quality-{e}.json",{}) for e in ENGINES]
    quality=[r if r and (ROOT/r["raw"]).exists() else {} for r in quality]
    agreement=optional(RESULTS/"quality-agreement.json",{})
    sections += ["## T3. Quality",table(["Engine","Examples","Correct","Execution accuracy","Invalid SQL","Timeout","Request errors"],[(e,r.get("examples","Not measured"),r.get("correct","Not measured"),fmt(r.get("execution_accuracy"),100,"%"),fmt(r.get("invalid_sql_rate"),100,"%"),fmt(r.get("timeout_rate"),100,"%"),fmt(r.get("request_error_rate"),100,"%")) for e,r in zip(ENGINES,quality)]),f"Cross-engine exact output agreement: {fmt(agreement.get('exact_output_agreement'),100,'%')} over {agreement.get('paired_successes','no measured')} paired successes. Normalized agreement: {fmt(agreement.get('normalized_sql_agreement'),100,'%')}. Disagreements are retained in quality-agreement.json."]
    initial=optional(RESULTS/"quality-sglang-initial.json")
    if initial and (ROOT/initial["raw"]).exists():
        sections.append(f"Initial SGLang auto-sized cache run: {initial['correct']}/{initial['scorable']} ({fmt(initial['execution_accuracy'],100,'%')}), before the shared fixed-cache configuration. Evidence: `{initial['raw']}`.")
    quality_timings=[]
    for engine,summary in zip(ENGINES,quality):
        if not summary:continue
        requests=read_jsonl(ROOT/summary["raw"])
        elapsed=max(r["finish_monotonic"] for r in requests)-min(r["sent_monotonic"] for r in requests)
        rating=summarize(requests,elapsed,[])
        launch=next((r for r in launches if summary["run_id"].endswith(r["launch_id"])),{})
        quality_timings.append((engine,launch.get("memory_fraction","Unavailable"),launch.get("kv_cache_tokens","Unavailable"),fmt(rating["output_tokens_per_second"]),fmt(rating["ttft_p95_ms"]),fmt(rating["tpot_p95_ms"]),fmt(rating["e2e_p95_ms"])))
    if quality_timings:
        sections += ["### Quality-pass timing", "These are the actual sequential quality pass requests, with SQL scoring between requests. The observed memory fractions differ and this data has no benchmark repetitions.",table(["Engine","Memory fraction","KV tokens","Output tok/s","TTFT p95 ms","TPOT p95 ms","E2E p95 ms"],quality_timings)]
        with (RESULTS/"quality-comparison.csv").open("w",newline="",encoding="utf-8") as stream:
            writer=csv.writer(stream);writer.writerow(["engine","memory_fraction","kv_cache_tokens","output_tokens_per_second","ttft_p95_ms","tpot_p95_ms","e2e_p95_ms","examples","correct","execution_accuracy","invalid_sql_rate","timeout_rate","request_error_rate"])
            for timing in quality_timings:
                rating=next(r for r in quality if r.get("engine")==timing[0]);writer.writerow([*timing,*[rating[k] for k in ("examples","correct","execution_accuracy","invalid_sql_rate","timeout_rate","request_error_rate")]])
    rows=[];scorecard=[]
    for c in (1,2,4,8,16,32,64):
        a,b=[baseline(groups,e,c) for e in ENGINES]
        comparison={}
        for key,label,higher,scale in METRICS:
            av,bv=median(a,key),median(b,key)
            if len(a)==len(b)==3 and av is not None and bv is not None and av!=bv:
                winner=ENGINES[0] if (av>bv)==higher else ENGINES[1];comparison[key]=winner
                if c in (1,16,64):
                    best,worst=(av,bv) if winner==ENGINES[0] else (bv,av)
                    scorecard.append((c,label,winner,fmt(abs(difference(best,worst)) if worst else None,1,"%")))
        for engine,data in zip(ENGINES,(a,b)):
            cells=[]
            for key,label,high,scale in METRICS:
                val=spread(data,key,scale);cells.append(f"**{val}**" if comparison.get(key)==engine else val)
            rows.append((engine,c,f"{len(data)}/3",*cells))
    sections += ["## T4. Main comparison"]
    if full:
        sections += ["Median [minimum–maximum] across available full repetitions. Winners require three completed repetitions on each engine.",table(["Engine","Concurrency","Reps",*[m[1] for m in METRICS]],rows)]
    elif smoke:
        sections += ["The reduced scope uses one short measured run per engine and concurrency, 5 measured requests per level. These are observed measurements without repetition bounds.",table(["Engine","Concurrency","Successful / measured",*[m[1] for m in METRICS]],[(r["engine"],r["concurrency"],f"{r['successful_requests']}/{r['measured_requests']}",*[fmt(r.get(key),scale) for key,_,_,scale in METRICS]) for r in sorted(smoke,key=lambda r:(r['concurrency'],r['engine']))])]
    else:sections.append("No short load measurements completed yet.")
    sections += ["## T5. Scorecard",table(["Concurrency","Metric","Winner","Relative difference"],scorecard) if scorecard else "Three-repetition ranking omitted at the user's reduced scope. T4 shows individual observed timings."]
    prefix_rows=[];seq_rows=[]
    for e in ENGINES:
        for w in ("W1","W2"):
            for c in (1,2,4,8,16,32,64):
                on=groups[(e,w,True,64,c)];off=groups[(e,w,False,64,c)]
                prefix_rows.append((e,w,c,f"{len(on)}/{len(off)}",fmt(median(on,"prefix_hit_fraction"),100,"%"),fmt(median(off,"prefix_hit_fraction"),100,"%"),fmt(difference(median(on,"ttft_p95_ms"),median(off,"ttft_p95_ms")),1,"%"),fmt(difference(median(on,"output_tokens_per_second"),median(off,"output_tokens_per_second")),1,"%")))
        for limit in (16,64,128):
            subset=groups[(e,"W1",True,limit,64)]
            seq_rows.append((e,limit,len(subset),spread(subset,"output_tokens_per_second"),spread(subset,"ttft_p95_ms"),spread(subset,"peak_vram_mib")))
    sections += ["## T6. Prefix caching ablation",table(["Engine","Workload","C","ON/OFF reps","ON hit rate","OFF hit rate","TTFT p95 change","Throughput change"],prefix_rows) if full else "Ablation omitted at the user's reduced scope. Both short tests use prefix caching.","## T7. Resources",table(["Engine","Launch","Cold start (s)","KV capacity (tokens)","Peak measured VRAM (MiB)"],[(r["engine"],r["launch_id"],fmt(r.get("cold_start_seconds")),r.get("kv_cache_tokens") or "Not measured",fmt(max((x['peak_vram_mib'] for x in full+smoke if (x.get('launch') or {}).get('launch_id')==r['launch_id'] and x.get('peak_vram_mib') is not None),default=None))) for r in launches if r['status']=="completed"]),"## T8. Sequence limits and quantization",table(["Engine","Sequence limit","Reps","Tok/s","TTFT p95 ms","Peak MiB"],seq_rows) if full else "Sequence-limit and quantization experiments omitted at the user's reduced scope."]
    charts=chart(groups if full else grouped(smoke),RESULTS/"charts",launches,"full" if full else "smoke")
    sections += ["## Charts",*(f"![{name}](charts/{name})" for name in charts)] if charts else ["## Charts","No full measurements available for plotting. No synthetic chart produced."]
    findings=[]
    for e,q in zip(ENGINES,quality):
        if q.get("execution_accuracy") is not None:findings.append(f"- {e}: {q['correct']}/{q['scorable']} scored examples correct ({q['execution_accuracy']*100:.2f}%).")
        complete=[r for r in full if r["engine"]==e]
        if complete:
            best=max(complete,key=lambda r:r["output_tokens_per_second"]);findings.append(f"- {e} highest observed full-run throughput was {best['output_tokens_per_second']:.2f} tokens/s in `{best['run_id']}`.")
    if agreement.get("exact_output_agreement") is not None:
        findings.append(f"- Identical outputs on {agreement['paired_successes']-len(agreement['disagreements'])}/{agreement['paired_successes']} paired requests ({agreement['exact_output_agreement']*100:.2f}%).")
    for c in (1,2):
        pair={r["engine"]:r for r in smoke if r["concurrency"]==c and r["workload"]=="W1" and r["prefix_cache"] and r["max_sequences"]==64}
        if set(pair)==set(ENGINES):
            a,b=pair["vllm"],pair["sglang"]
            faster,slower=sorted((a,b),key=lambda r:r["output_tokens_per_second"],reverse=True)
            delta=difference(faster["output_tokens_per_second"],slower["output_tokens_per_second"])
            if delta is not None:findings.append(f"- At concurrency {c}, the single short {faster['engine']} run delivered {faster['output_tokens_per_second']:.2f} tokens/s vs {slower['output_tokens_per_second']:.2f} from {slower['engine']} ({delta:.2f}% higher).")
    for engine in ENGINES:
        measurements=[r['peak_vram_mib'] for r in smoke if r['engine']==engine and r.get('peak_vram_mib') is not None]
        if measurements:findings.append(f"- {engine} peak sampled VRAM across the short runs: {max(measurements):.2f} MiB.")
    sections += ["## Findings", "\n".join(findings) or "No measured two-engine conclusions are available.","## Failures and observability"]
    failures=[]
    for r in launches:
        if r["status"]=="completed":continue
        log=RESULTS/"logs"/f"{r['launch_id']}.log"
        details=r.get("error_log_excerpt",[])
        if not details and log.exists():
            details=[line for line in log.read_text(encoding="utf-8",errors="replace").splitlines() if "ValueError:" in line or "OutOfMemoryError" in line][-2:]
        failures.append((r["launch_id"],r.get("error","Smoke failed")+" "+" ".join(details)))
    for e in ENGINES:
        failure=optional(RESULTS/f"quality-{e}-failure.json")
        if failure:failures.append((e+" quality",failure["error"]))
        panels=optional(RESULTS/"observability"/f"{e}-panel-validation.json",[])
        sections.append(f"{e}: {sum(r['has_data'] for r in panels)}/{len(panels)} panels with data." if panels else f"{e}: panel validation unavailable.")
        if panels:sections.append("Empty panels: "+(", ".join(r["panel"] for r in panels if not r["has_data"]) or "none"))
    failures.extend((f"{r['experiment']} {r['engine']} {r['workload']}",r["error"]) for r in optional(RESULTS/"benchmark-failures.json",[]))
    sections += [table(["Run","Observed failure"],failures) if failures else "No recorded failures.","## Caveats","Single RTX 5060 laptop GPU and WSL2/Docker environment. The selected 3B model differs from the 0.5B placeholder in the original task. Model size, memory pressure, launch/scheduling overhead, laptop thermals and a small held-out subset limit generalization. Native metric semantics and cache implementations may differ. Results are local measurements of one merged checkpoint. No submissions or weight uploads."]
    (RESULTS/"REPORT.md").write_text("\n\n".join(sections)+"\n",encoding="utf-8")
    if full or smoke:
        fields=["run_id","profile","engine","workload","prefix_cache","max_sequences","concurrency","repetition",*[m[0] for m in METRICS],"prefix_hit_fraction","peak_temperature_c","mean_sm_clock_mhz","thermal_throttled"]
        with (RESULTS/"comparison.csv").open("w",newline="",encoding="utf-8") as stream:
            writer=csv.DictWriter(stream,fieldnames=fields,extrasaction="ignore");writer.writeheader();writer.writerows(full+smoke)
    print(f"Report: {RESULTS/'REPORT.md'} ({len(full)}/{expected} full repetitions)")


if __name__=="__main__":main()
