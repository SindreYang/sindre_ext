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
    failures = {}
    for name in sindre_ext.get_extensions():
        try:
            getattr(sindre_ext, name)
            print(f"IMPORT PASS {name}", flush=True)
        except Exception as exc:
            failures[name] = repr(exc)
            print(f"IMPORT FAIL {name}: {exc!r}", flush=True)
    if failures:
        raise RuntimeError(f"统一 wheel 导入失败: {failures}")
    from sindre_ext import diso
    from simple_knn import _C as simple_knn_native
    import custom_rasterizer_kernel
    assert simple_knn_native.__file__.endswith((".so", ".pyd"))
    assert custom_rasterizer_kernel.__file__.endswith((".so", ".pyd"))
    print("GPU:", torch.cuda.get_device_name(), flush=True)
    axis = torch.linspace(-1, 1, 16, device="cuda")
    xyz = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1)
    sdf = (xyz.square().sum(-1) - 0.5).requires_grad_()
    vertices, faces = diso.DiffMC()(sdf)
    assert vertices.numel() and faces.numel()
    assert torch.isfinite(vertices).all()
    vertices.square().sum().backward()
    torch.cuda.synchronize()
    assert sdf.grad is not None and torch.isfinite(sdf.grad).all()
    # 真实 CUDA 算子：scatter、KNN、FlashAttention 与稀疏卷积。
    from sindre_ext import torch_scatter, flash_attn
    from pytorch3d.ops import knn_points
    import spconv.pytorch as spconv
    importlib.import_module("cumm.core_cc")
    importlib.import_module("spconv.core_cc")
    x = torch.arange(8, device="cuda", dtype=torch.float32).requires_grad_()
    idx = torch.tensor([0,0,0,0,1,1,1,1], device="cuda")
    sums = torch_scatter.scatter_add(x, idx)
    torch.testing.assert_close(sums, torch.tensor([6.,22.],device="cuda"))
    sums.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))
    p = torch.randn(1,16,3,device="cuda")
    assert torch.allclose(knn_points(p,p,K=1).dists, torch.zeros(1,16,1,device="cuda"), atol=1e-5)
    q = torch.randn(1,32,2,32,device="cuda",dtype=torch.float16,requires_grad=True)
    y = flash_attn.flash_attn_func(q,q,q)
    assert torch.isfinite(y).all()
    y.float().sum().backward()
    assert torch.isfinite(q.grad).all()
    features = torch.randn(2,8,device="cuda",requires_grad=True)
    indices = torch.tensor([[0,1,1,1],[0,1,1,2]], device="cuda",dtype=torch.int32)
    sparse = spconv.SparseConvTensor(features, indices, [4,4,4], 1)
    layer = spconv.SubMConv3d(8,8,3,bias=False).cuda()
    result = layer(sparse).features
    assert result.shape == features.shape and torch.isfinite(result).all()
    result.sum().backward()
    torch.cuda.synchronize()
    assert features.grad is not None and torch.isfinite(features.grad).all()
    print("CUDA native smoke passed", flush=True)


if __name__ == "__main__":
    main()
