"""目标 GPU 和硬件专属优化的显式能力检查。"""
from pathlib import Path
import json

# 架构目标代表构建和验收要求，不代表所有可选内核均已实测。
SUPPORTED_GPU_ARCHS = ((8, 6), (8, 9), (12, 0))
_FEATURE_MINIMUM = {"fp32": (8, 6), "fp16": (8, 6), "bf16": (8, 6),
                    "tf32": (8, 6), "flash_attention2": (8, 6),
                    "fp8_tensor_core": (8, 9), "fp4_tensor_core": (12, 0)}


def get_gpu_compatibility(device=None):
    """查询指定显卡的硬件能力和 wheel 声明的目标架构，不触发原生扩展导入。"""
    import torch
    if not torch.cuda.is_available():
        return {"available": False, "supported": False, "reason": "CUDA GPU 不可用"}
    capability = tuple(torch.cuda.get_device_capability(device))
    info = Path(__file__).with_name("_build_info.json")
    arch = json.loads(info.read_text(encoding="utf-8")).get("arch", "") if info.is_file() else ""
    declared = {part.removesuffix("+PTX") for part in arch.replace(" ", ";").split(";")}
    target = f"{capability[0]}.{capability[1]}"
    family_supported = capability in SUPPORTED_GPU_ARCHS
    wheel_target = target in declared
    return {"available": True, "name": torch.cuda.get_device_name(device),
            "capability": capability, "supported": family_supported and wheel_target,
            "family_supported": family_supported, "wheel_target": wheel_target,
            "features": {name: family_supported and capability >= minimum
                         for name, minimum in _FEATURE_MINIMUM.items()},
            "reason": "" if family_supported and wheel_target else "显卡架构不在此 wheel 声明的支持范围"}


def require_gpu_feature(feature, device=None):
    """硬件特性不可用时明确报错；调用方可以选择通用实现，不静默降级精度。"""
    if feature not in _FEATURE_MINIMUM:
        raise ValueError(f"未知 GPU 特性: {feature}")
    status = get_gpu_compatibility(device)
    if not status.get("supported") or not status.get("features", {}).get(feature):
        raise NotImplementedError(f"{feature} 不支持；请使用兼容的通用实现。{status.get('reason', '')}")
