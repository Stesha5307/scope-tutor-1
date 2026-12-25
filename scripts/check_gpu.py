"""Check the active Mac and execute a known product on MLX Metal. No model needed."""

import json
import platform
import shutil
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import psutil


def check_gpu():
    import mlx.core as mx

    if not mx.metal.is_available() or not mx.is_available(mx.gpu):
        raise RuntimeError("MLX cannot access Metal. Check device permissions and macOS.")
    mx.set_default_device(mx.gpu)
    a = mx.array([[1.0, 2.0], [3.0, 4.0]])
    b = mx.array([[5.0, 6.0], [7.0, 8.0]])
    product = mx.matmul(a, b, stream=mx.gpu)
    mx.eval(product)
    mx.synchronize(mx.gpu)
    actual = product.tolist()
    if actual != [[19.0, 22.0], [43.0, 50.0]]:
        raise RuntimeError(f"Incorrect GPU matrix product {actual}")
    info = mx.device_info(mx.gpu)
    return {
        "device": str(mx.default_device()),
        "metal": True,
        "name": info.get("device_name"),
        "recommended_working_set_bytes": info.get("max_recommended_working_set_size"),
        "verified_product": actual,
    }


def snapshot():
    memory = psutil.virtual_memory()
    return {
        "utc": datetime.now(timezone.utc).isoformat(),
        "macos": platform.mac_ver()[0],
        "machine": platform.machine(),
        "python": platform.python_version(),
        "packages": {k: version(k) for k in ("mlx", "mlx-metal", "mlx-lm", "transformers")},
        "unified_bytes": memory.total,
        "available_bytes_estimate": memory.available,
        "free_disk_bytes": shutil.disk_usage(Path(__file__).parent).free,
        "gpu": check_gpu(),
    }


if __name__ == "__main__":
    print(json.dumps(snapshot(), indent=2))
