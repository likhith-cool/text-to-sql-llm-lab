"""Read-only NVIDIA GPU exporter, used as a GPU-utility container."""
import json
from pathlib import Path

from prometheus_client import REGISTRY, start_http_server
from prometheus_client.core import GaugeMetricFamily

from gpu import sample


class GPUCollector:
    def collect(self):
        try:
            active = json.loads(Path("/results/active.json").read_text(encoding="utf-8"))
            engine = active.get("engine", "idle")
        except (OSError, ValueError):
            engine = "idle"
        for key, value in sample().items():
            if key == "timestamp" or value is None:
                continue
            family = GaugeMetricFamily("llmlab_gpu_" + key, "NVML " + key, labels=["engine"])
            family.add_metric([engine], float(value))
            yield family


if __name__ == "__main__":
    REGISTRY.register(GPUCollector())
    start_http_server(9835)
    import time
    while True:
        time.sleep(30)
