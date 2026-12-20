"""Prometheus client measurements; all labels and measurements are explicit."""
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, start_http_server


class ClientMetrics:
    def __init__(self, port=9109):
        registry = CollectorRegistry()
        self.requests = Counter("llmlab_client_requests_total", "Completed requests by outcome", ["engine", "status"], registry=registry)
        self.input = Counter("llmlab_client_prompt_tokens_total", "Prompt tokens from completed requests", ["engine"], registry=registry)
        self.output = Counter("llmlab_client_generated_tokens_total", "Generated tokens from completed requests", ["engine"], registry=registry)
        self.running = Gauge("llmlab_client_running_requests", "Client requests currently in flight", ["engine"], registry=registry)
        buckets = (.005,.01,.02,.05,.1,.2,.5,1,2,5,10,20,40,80,160,300)
        self.ttft = Histogram("llmlab_client_ttft_seconds", "Time to first nonempty SSE text chunk", ["engine"], buckets=buckets, registry=registry)
        self.e2e = Histogram("llmlab_client_e2e_seconds", "End-to-end request time", ["engine"], buckets=buckets, registry=registry)
        self.tpot = Histogram("llmlab_client_tpot_seconds", "Per-output-token time after first token", ["engine"], buckets=buckets, registry=registry)
        self.itl = Histogram("llmlab_client_chunk_interval_seconds", "Client inter-chunk interval; a chunk may contain multiple tokens", ["engine"], buckets=buckets, registry=registry)
        for engine in ("vllm", "sglang"):
            for status in ("ok", "http_error", "timeout", "aborted", "client_error", "stream_error", "prompt_token_mismatch"):
                self.requests.labels(engine, status)
            for counter in (self.input,self.output,self.running,self.ttft,self.e2e,self.tpot,self.itl):
                counter.labels(engine)
        self.server, self.thread = start_http_server(port, addr="0.0.0.0", registry=registry)

    def record(self, result):
        engine = result["engine"]
        self.requests.labels(engine, result["status"]).inc()
        if result["status"] != "ok":
            return
        self.input.labels(engine).inc(result["input_tokens"])
        self.output.labels(engine).inc(result["output_tokens"])
        self.e2e.labels(engine).observe(result["finish_seconds"])
        if result["first_token_seconds"] is not None:
            self.ttft.labels(engine).observe(result["first_token_seconds"])
        if result["tpot_seconds"] is not None:
            self.tpot.labels(engine).observe(result["tpot_seconds"])
        chunks = result["chunk_arrivals_seconds"]
        for first, second in zip(chunks, chunks[1:]):
            self.itl.labels(engine).observe(second-first)

    def close(self):
        self.server.shutdown()
        self.thread.join(timeout=3)
