"""Read-only Mac resource samples. No MLX import, model, data or training command."""

import json
import os
import platform
import subprocess
import time
from datetime import datetime, timezone
from importlib.metadata import version

import psutil

from scripts.fetch_qwen import ROOT, checksum
from scripts.mathdial import encode

TARGET = 10 * 2**30  # Planning target in docs/ENVIRONMENT.md


def sample():
    memory = psutil.virtual_memory()
    swap = psutil.swap_memory()
    pressure = subprocess.check_output(
        ["/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level"],
        text=True, timeout=5,
    )
    return {"utc": datetime.now(timezone.utc).isoformat(),
            "total_bytes": memory.total, "available_estimate": memory.available,
            "swap_used": swap.used, "swap_total": swap.total,
            "pressure_code": int(pressure.strip())}


def summarize(samples):
    if len(samples) < 3:
        raise ValueError("need at least three observations")
    available = [s["available_estimate"] for s in samples]
    swap = [s["swap_used"] for s in samples]
    if any(not 0 <= s["available_estimate"] <= s["total_bytes"]
           or not 0 <= s["swap_used"] <= s["swap_total"] for s in samples):
        raise ValueError("invalid memory reading")
    return {
        "available_min": min(available), "available_max": max(available),
        "all_at_or_above_target": min(available) >= TARGET,
        "swap_change": swap[-1] - swap[0],
        "successive_swap_increases": any(a < b < c for a, b, c in zip(swap, swap[1:], swap[2:])),
        "pressure_codes": [s["pressure_code"] for s in samples],
    }


def main():
    os.umask(0o077)
    samples = []
    for i in range(3):
        if i:
            time.sleep(2)
        samples.append(sample())
    summary = summarize(samples)
    report = {
        "target_bytes": TARGET, "samples": samples, "summary": summary,
        "python": platform.python_version(), "macos": platform.mac_ver()[0],
        "psutil": version("psutil"), "script": checksum(ROOT / "scripts/check_headroom.py"),
    }
    out = ROOT / "results/phase4/headroom"
    out.mkdir(parents=True, exist_ok=True)
    path = out / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json")
    with path.open("xb") as f:
        f.write(encode(report))
    print(json.dumps(summary, indent=2))
    print(path.name, checksum(path))


if __name__ == "__main__":
    main()
