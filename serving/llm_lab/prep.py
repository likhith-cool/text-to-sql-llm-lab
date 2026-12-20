"""Merge the selected adapter into its exact BF16/FP16 base and prepare prompts."""
import gc
import math
import os
import statistics
import tempfile
import time
import zipfile
from pathlib import Path

from .common import ROOT, RESULTS, CONFIG, file_hash, path, read_json, read_jsonl, write_json


def messages(row, template):
    user = template["user"].format(schema=row["schema"], question=row["question"])
    if row.get("evidence"):
        user += template["evidence_suffix"].format(evidence=row["evidence"])
    return [{"role": "system", "content": template["system"]}, {"role": "user", "content": user}]


def main():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("The CUDA-enabled preparation interpreter is required for the five-example sanity check")
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    dtype_name = "bfloat16" if dtype == torch.bfloat16 else "float16"
    adapter_dir = path("model_path")
    adapter_config = read_json(adapter_dir / "adapter_config.json")
    if adapter_config["base_model_name_or_path"] != CONFIG["base_model"] or adapter_config["revision"] != CONFIG["base_revision"]:
        raise ValueError("Configured base model and revision must exactly match the adapter")
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir, local_files_only=True)
    merged = ROOT / "models" / "merged"
    manifest_path = RESULTS / "model.json"
    source_hash = file_hash(adapter_dir / "adapter_model.safetensors")
    if merged.exists():
        manifest = read_json(manifest_path)
        if manifest["adapter_sha256"] != source_hash or manifest["dtype"] != dtype_name:
            raise ValueError("Existing merged weights do not match the adapter or detected dtype")
        for filename, expected in manifest["weights_sha256"].items():
            if file_hash(merged / filename) != expected:
                raise ValueError(f"Merged weight hash changed: {filename}")
    else:
        merged.parent.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        base = AutoModelForCausalLM.from_pretrained(CONFIG["base_model"], revision=CONFIG["base_revision"], dtype=dtype, device_map="cpu", local_files_only=True, low_cpu_mem_usage=True)
        peft = PeftModel.from_pretrained(base, adapter_dir, is_trainable=False, local_files_only=True)
        model = peft.merge_and_unload(safe_merge=True)
        with tempfile.TemporaryDirectory(dir=merged.parent, prefix=".merge-") as temp:
            output = Path(temp) / "merged"
            model.save_pretrained(output, safe_serialization=True, max_shard_size="2GB")
            tokenizer.save_pretrained(output)
            output.rename(merged)
        del model, peft, base
        gc.collect()
        manifest = {"base_model": CONFIG["base_model"], "revision": CONFIG["base_revision"], "adapter_sha256": source_hash, "dtype": dtype_name, "merge_seconds": round(time.perf_counter()-started, 3), "weights_sha256": {p.name: file_hash(p) for p in sorted(merged.glob("*.safetensors"))}, "weights_bytes": sum(p.stat().st_size for p in merged.glob("*.safetensors")), "tokenizer_sha256": file_hash(merged / "tokenizer.json"), "chat_template_sha256": file_hash(merged / "chat_template.jinja")}
        write_json(manifest_path, manifest)
    template = read_json(path("prompt_template_file"))
    subset_path = path("eval_subset_file")
    subset = read_json(subset_path) if subset_path.suffix == ".json" else [row["id"] for row in read_jsonl(subset_path)]
    if len(subset) != len(set(subset)) or set(subset) != set(read_json(path("matching_0_5b_subset"))["evaluated_ids"]):
        raise ValueError("3B and original matched held-out IDs differ")
    prepared = read_jsonl(path("prepared_dev_file"))
    rows = []
    for row in prepared:
        chat = messages(row, template)
        ids = tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=True, return_dict=True)["input_ids"]
        text = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        db = path("spider_dir") / "database" / row["db_id"] / f"{row['db_id']}.sqlite"
        if not db.is_file():
            raise FileNotFoundError(db)
        rows.append({"id": row["id"], "db_id": row["db_id"], "prompt": text, "prompt_ids": ids, "prompt_tokens": len(ids), "gold_sql": row["query"], "database": str(db.relative_to(path("spider_dir")))})
    data_dir = ROOT / "data"
    data_dir.mkdir(exist_ok=True)
    with (data_dir / "prompts.jsonl").open("w", encoding="utf-8") as out:
        import json
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    with zipfile.ZipFile(path("spider_archive")) as archive:
        (data_dir / "tables.json").write_bytes(archive.read("spider_data/tables.json"))
    by_id = {row["id"]: row for row in rows}
    if not set(subset).issubset(by_id):
        raise ValueError("Held-out subset contains unknown IDs")
    write_json(data_dir / "eval_ids.json", subset)
    lengths = [row["prompt_tokens"] for row in rows]
    max_length = math.ceil((max(lengths) + CONFIG["max_tokens"] + 32) / 256) * 256
    stop_ids = read_json(merged / "generation_config.json").get("eos_token_id", tokenizer.eos_token_id)
    if isinstance(stop_ids, int):
        stop_ids = [stop_ids]
    stop_text = [tokenizer.convert_ids_to_tokens(index) for index in stop_ids]
    stats = {"dev_count": len(rows), "quality_count": len(subset), "prompt_length": {"min": min(lengths), "median": statistics.median(lengths), "p95": statistics.quantiles(lengths, n=100, method="inclusive")[94], "max": max(lengths)}, "context_length": max_length, "max_tokens": CONFIG["max_tokens"], "stop_token_ids": stop_ids, "stop_text": stop_text, "prompt_sha256": file_hash(data_dir / "prompts.jsonl"), "eval_ids_sha256": file_hash(data_dir / "eval_ids.json")}
    write_json(RESULTS / "prompts.json", stats)
    print(f"Prepared {len(rows)} exact dev prompts, context={max_length}, held-out={len(subset)}", flush=True)
    # Acceptance: load the actual merged checkpoint on the GPU and preserve 5 outputs.
    sanity = RESULTS / "merge-sanity.json"
    if sanity.exists() and read_json(sanity).get("adapter_sha256") == source_hash:
        print(sanity)
        return
    model = AutoModelForCausalLM.from_pretrained(merged, dtype=dtype, device_map={"":0}, local_files_only=True)
    model.eval()
    samples = []
    with torch.inference_mode():
        for id in subset[:5]:
            row = by_id[id]
            ids = torch.tensor([row["prompt_ids"]], device=model.device)
            output = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=CONFIG["max_tokens"], do_sample=False, eos_token_id=stop_ids, pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
            prediction = tokenizer.decode(output[0, ids.shape[1]:], skip_special_tokens=True)
            samples.append({"id": id, "prediction": prediction, "gold_sql": row["gold_sql"], "plausible_sql": prediction.strip().lower().startswith(("select", "with"))})
            print(id, prediction, flush=True)
    write_json(sanity, {"adapter_sha256": source_hash, "dtype": dtype_name, "samples": samples, "peak_gpu_mib": torch.cuda.max_memory_allocated()/2**20})
    if not all(sample["plausible_sql"] for sample in samples):
        raise RuntimeError("Merged model failed the five-prompt SQL sanity check")


if __name__ == "__main__":
    main()
