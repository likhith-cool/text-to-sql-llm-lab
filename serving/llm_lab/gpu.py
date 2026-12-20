"""NVML memory-release checks and sampled GPU telemetry."""
import time
from datetime import datetime, timezone

import pynvml as nv


def sample():
    nv.nvmlInit()
    handle = nv.nvmlDeviceGetHandleByIndex(0)
    memory = nv.nvmlDeviceGetMemoryInfo(handle)
    def value(function, *args):
        try:
            return function(handle, *args)
        except (nv.NVMLError, AttributeError):
            return None
    utilization = value(nv.nvmlDeviceGetUtilizationRates)
    power = value(nv.nvmlDeviceGetPowerUsage)
    # Some WSL idle readings expose an invalid driver sentinel. Retain the
    # raw value for diagnosis and omit impossible wattage from the dashboard.
    invalid_power = power if power is not None and power > 1_000_000 else None
    if invalid_power is not None:power=None
    try:
        flags = nv.nvmlDeviceGetCurrentClocksEventReasons(handle)
    except (nv.NVMLError, AttributeError):
        try: flags = nv.nvmlDeviceGetCurrentClocksThrottleReasons(handle)
        except (nv.NVMLError, AttributeError): flags = None
    # Idle, application-clock settings and power cap alone do not establish thermal throttling.
    thermal_bits = getattr(nv, "nvmlClocksEventReasonHwThermalSlowdown", 0x40) | getattr(nv, "nvmlClocksEventReasonSwThermalSlowdown", 0x20)
    return {"timestamp": datetime.now(timezone.utc).isoformat(), "memory_used_mib": memory.used/2**20,
            "memory_total_mib": memory.total/2**20, "gpu_utilization_percent": utilization.gpu if utilization else None,
            "power_watts": power/1000 if power is not None else None, "invalid_power_milliwatts": invalid_power,
            "temperature_c": value(nv.nvmlDeviceGetTemperature, nv.NVML_TEMPERATURE_GPU),
            "sm_clock_mhz": value(nv.nvmlDeviceGetClockInfo, nv.NVML_CLOCK_SM),
            "clock_event_flags": flags, "thermal_throttling": bool(flags & thermal_bits) if flags is not None else None}


def serving_sample():
    """Use NVML inside WSL, where actual container GPU allocations are visible."""
    import httpx
    base="http://127.0.0.1:9090/api/v1/query"
    selector='{__name__=~"llmlab_gpu_.*"}'
    with httpx.Client(trust_env=False,timeout=5) as client:
        response=client.get(base,params={"query":selector});response.raise_for_status()
        readings=response.json()["data"]["result"]
        response=client.get(base,params={"query":"timestamp(llmlab_gpu_memory_used_mib)"});response.raise_for_status()
        times=response.json()["data"]["result"]
    if not times or time.time()-max(float(x["value"][1]) for x in times)>8:
        raise RuntimeError("GPU exporter scrape missing or stale; check make obs-up")
    result={item["metric"]["__name__"].removeprefix("llmlab_gpu_"):float(item["value"][1]) for item in readings}
    for key in ("power_watts","temperature_c","sm_clock_mhz","gpu_utilization_percent","thermal_throttling","clock_event_flags"):
        result.setdefault(key,None)
    result["timestamp"]=datetime.now(timezone.utc).isoformat()
    result["source"]="WSL2 NVML exporter via Prometheus"
    if result["power_watts"] is not None and result["power_watts"]>1000:
        result["invalid_power_milliwatts"]=result["power_watts"]*1000
        result["power_watts"]=None
    if "memory_used_mib" not in result:raise RuntimeError("GPU exporter did not report memory")
    return result


def wait_released(baseline, tolerance=128, timeout=90, reader=sample):
    deadline = time.monotonic() + timeout
    observations = []
    consecutive = 0
    while time.monotonic() < deadline:
        current = reader()
        observations.append(current)
        if current["memory_used_mib"] <= baseline + tolerance:
            consecutive += 1
            if consecutive >= 3:
                return observations
        else:
            consecutive = 0
        time.sleep(2)
    raise RuntimeError(f"NVML VRAM release failed: baseline={baseline:.1f} MiB, current={observations[-1]['memory_used_mib']:.1f} MiB")
