"""在独立 GPU 环境验收统一 wheel，不借用源码树或外部扩展。"""
import importlib
import torch
import sindre_ext


def main():
    """验证内部模块归属及至少一个可微网格生成操作。"""
    if not torch.cuda.is_available():
        raise RuntimeError("必须使用真实 CUDA GPU")
    for name in ("pointops", "pointops2", "pointgroup_ops", "diso"):
        module = getattr(sindre_ext, name)
        assert module.__name__ == f"sindre_ext.{name}"
        native = importlib.import_module(f"sindre_ext.{name}._C")
        assert native.__file__.endswith((".so", ".pyd"))
    # 全量 wheel 不能遗漏任何登记的模块。
    for name in sindre_ext.get_extensions():
        getattr(sindre_ext, name)
    from sindre_ext import diso
    axis = torch.linspace(-1, 1, 16, device="cuda")
    xyz = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1)
    sdf = (xyz.square().sum(-1) - 0.5).requires_grad_()
    vertices, faces = diso.DiffMC()(sdf)
    assert vertices.numel() and faces.numel()
    assert torch.isfinite(vertices).all()
    vertices.square().sum().backward()
    torch.cuda.synchronize()
    assert sdf.grad is not None and torch.isfinite(sdf.grad).all()
    print("CUDA native smoke passed")


if __name__ == "__main__":
    main()
