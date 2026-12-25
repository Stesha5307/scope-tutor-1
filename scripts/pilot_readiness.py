"""Live, read-only pilot admission check. This command never runs a model."""

import argparse
import os
import platform
from datetime import datetime, timezone
from importlib.metadata import version

from scripts.fetch_qwen import ROOT, checksum
from scripts.mathdial import encode
from scripts.smoke_test import STUDY
from training.pilot_guard import Guard, PilotStop, TARGET


def assess(guard):
    """Gate host resources separately from all study or authorization decisions."""
    try:
        guard.enter()
    except PilotStop as exc:
        reason = str(exc)
    else:
        reason = None
    return {
        "check_only": True, "launch_supported": False, "optimizer_updates": 0,
        "target_bytes": TARGET, "memory_check_passed": reason is None,
        "memory_stop": reason, "readings": guard.trace,
    }


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    os.umask(0o077)
    # No MLX allocations in this standalone process. A future model driver
    # must instead supply the synchronized, cumulative MLX peak.
    report = assess(Guard(peak=lambda: 0))
    report.update(
        end_utc=datetime.now(timezone.utc).isoformat(), psutil=version("psutil"),
        python=platform.python_version(), macos=platform.mac_ver()[0],
        study_status=STUDY["status"], training_enabled=STUDY["pilot"]["train"],
        sources={p: checksum(ROOT / p) for p in (
            "scripts/pilot_readiness.py", "training/pilot_guard.py",
            "scripts/check_headroom.py", "configs/study.toml")},
    )
    directory = ROOT / "results/phase4/pilot-readiness"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json")
    with path.open("xb") as f:
        f.write(encode(report))
    print("Memory check only. Training cannot start from this command.")
    for row in report["readings"]:
        print(row["utc"], f'{row["available_estimate"] / 2**30:.2f} GiB available,',
              f'{row["swap_used"] / 2**30:.2f} GiB swap, pressure code {row["pressure_code"]}')
    print(path.name, checksum(path))
    if report["memory_stop"]:
        print("Memory check blocked:", report["memory_stop"])
        raise SystemExit(2)
    print("Entry memory checks passed for these readings only.")


if __name__ == "__main__":
    main()
