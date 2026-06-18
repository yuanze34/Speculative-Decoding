from __future__ import annotations

import argparse
import json
import sys
from typing import Any


def _safe_property(core: Any, device: str, name: str) -> Any:
    try:
        return core.get_property(device, name)
    except Exception as exc:  # OpenVINO plugins expose different property sets.
        return f"<unavailable: {type(exc).__name__}: {exc}>"


def _role_hint(device: str, full_name: str) -> str:
    normalized = full_name.lower()
    if device == "CPU":
        return "cpu_baseline"
    if "igpu" in normalized or "integrated" in normalized:
        return "draft_candidate"
    if "dgpu" in normalized or "arc" in normalized:
        return "verify_candidate"
    if device.startswith("GPU"):
        return "gpu_candidate"
    if device == "NPU":
        return "future_low_power_candidate"
    return "unknown"


def _recommended_mapping(devices: list[dict[str, Any]]) -> dict[str, str] | None:
    draft = next((item for item in devices if item["role_hint"] == "draft_candidate"), None)
    verify = next((item for item in devices if item["role_hint"] == "verify_candidate"), None)

    gpu_devices = [item for item in devices if item["device"].startswith("GPU")]
    if draft is None and gpu_devices:
        draft = gpu_devices[0]
    if verify is None and len(gpu_devices) > 1:
        verify = gpu_devices[1]

    if draft is None or verify is None:
        return None
    return {
        "draft_device": draft["device"],
        "verify_device": verify["device"],
    }


def collect_devices() -> dict[str, Any]:
    try:
        import openvino as ov
    except ImportError as exc:
        raise SystemExit(
            "OpenVINO is not installed. Install it with: python -m pip install '.[intel]'"
        ) from exc

    core = ov.Core()
    devices: list[dict[str, Any]] = []
    for device in core.available_devices:
        full_name = _safe_property(core, device, "FULL_DEVICE_NAME")
        info = {
            "device": device,
            "full_name": full_name,
            "role_hint": _role_hint(device, str(full_name)),
            "device_type": _safe_property(core, device, "DEVICE_TYPE"),
            "optimization_capabilities": _safe_property(
                core, device, "OPTIMIZATION_CAPABILITIES"
            ),
        }
        devices.append(info)

    return {
        "available_devices": core.available_devices,
        "devices": devices,
        "recommended_mapping": _recommended_mapping(devices),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Probe OpenVINO devices for HeteroSpec.")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    args = parser.parse_args()

    result = collect_devices()
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
        return

    print("OpenVINO devices")
    print("----------------")
    for item in result["devices"]:
        print(f"{item['device']}: {item['full_name']}")
        print(f"  role_hint: {item['role_hint']}")
        print(f"  device_type: {item['device_type']}")
        print(f"  optimization_capabilities: {item['optimization_capabilities']}")

    mapping = result["recommended_mapping"]
    if mapping is None:
        print("\nNo two-device GPU mapping was inferred.")
        print("Start with CPU draft + GPU verify, or inspect OpenVINO device names manually.")
        return

    print("\nRecommended heterogeneous mapping")
    print("---------------------------------")
    print(f"draft_device: {mapping['draft_device']}")
    print(f"verify_device: {mapping['verify_device']}")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:
        print(f"OpenVINO probe failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc