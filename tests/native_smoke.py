"""在独立 GPU 环境验收统一 wheel，不借用源码树或外部扩展。"""
import importlib
import torch
import sindre_ext


def check_geometry():
    """检查重点三维扩展的真实 CUDA 运算和可微渲染。"""
    from sindre_ext import cumesh, flex_gemm, o_voxel
    from nvdiffrast import torch as dr
    from simple_knn import _C as knn
    from o_voxel.serialize import encode_seq, decode_seq

    # CuMesh: 单位正方形的两个三角形有 5 条边，法线为 +Z。
    vertices = torch.tensor([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]], device="cuda")
    faces = torch.tensor([[0, 1, 2], [0, 2, 3]], dtype=torch.int32, device="cuda")
    mesh = cumesh.CuMesh()
    mesh.init(vertices, faces)
    mesh.compute_face_normals()
    mesh.get_edges()
    assert mesh.num_vertices == 4 and mesh.num_faces == 2 and mesh.num_edges == 5
    normals = mesh.read_face_normals()
    torch.testing.assert_close(normals, torch.tensor([[0., 0., 1.], [0., 0., 1.]], device="cuda"))
    torch.cuda.synchronize()
    print("OP PASS cumesh normals and edges", flush=True)

    # O-Voxel 与 FlexGEMM: Morton/Hilbert 序列必须无损往返。
    coords = torch.tensor([[0, 0, 0], [1, 2, 3], [7, 4, 1], [9, 8, 7], [31, 31, 31]],
                          dtype=torch.int32, device="cuda")
    batched = torch.cat([torch.zeros((len(coords), 1), dtype=torch.int32, device="cuda"), coords], dim=1)
    shape = torch.Size([1, 1, 32, 32, 32])
    for mode in ("z_order", "hilbert"):
        code = encode_seq(coords, mode=mode)
        recovered = decode_seq(code, mode=mode)
        torch.testing.assert_close(recovered.to(torch.int32), coords)
        code = flex_gemm.ops.serialize.encode_seq(batched, shape, mode=mode)
        recovered = flex_gemm.ops.serialize.decode_seq(code, shape, mode=mode)
        torch.testing.assert_close(recovered.to(torch.int32), batched)
    torch.cuda.synchronize()
    print("OP PASS o_voxel and flex_gemm coordinate roundtrip", flush=True)

    # simple_knn: 四个单位正方形顶点的三个邻点平方距离均值为 4/3。
    distances = knn.distCUDA2(vertices.contiguous())
    torch.testing.assert_close(distances, torch.full((4,), 4. / 3., device="cuda"), atol=1e-5, rtol=1e-5)
    torch.cuda.synchronize()
    print("OP PASS simple_knn distance", flush=True)

    # nvdiffrast: 真正执行光栅化与顶点属性插值反向传播。
    pos = torch.tensor([[[-0.8, -0.8, 0., 1.], [0.8, -0.8, 0., 1.], [0., 0.8, 0., 1.]]],
                       dtype=torch.float32, device="cuda", requires_grad=True)
    tri = torch.tensor([[0, 1, 2]], dtype=torch.int32, device="cuda")
    attr = torch.tensor([[[1., 0.], [0., 1.], [0.5, 0.5]]], device="cuda", requires_grad=True)
    ctx = dr.RasterizeCudaContext(device=torch.device("cuda"))
    rast, _ = dr.rasterize(ctx, pos, tri, resolution=[32, 32])
    mask = rast[..., 3] > 0
    assert mask.any() and (~mask).any()
    image, _ = dr.interpolate(attr, rast, tri)
    image.square().sum().backward()
    assert attr.grad is not None and torch.isfinite(attr.grad).all() and attr.grad.abs().sum() > 0
    assert pos.grad is not None and torch.isfinite(pos.grad).all()
    torch.cuda.synchronize()
    print("OP PASS nvdiffrast rasterize and interpolate backward", flush=True)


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
    # 上游默认不链接 CUDA Driver API，非零 GPU full 需要 TV_USE_CUDA_DRIVER。
    # 保持其可移植构建方式，独立验收已支持的设备分配、非零数据复制与原地清零。
    from cumm import tensorview as tv
    import numpy as np
    assert not tv.is_cpu_only()
    expected = np.arange(64, dtype=np.float32) * 0.25 - 3.0
    device_tensor = tv.from_numpy(expected).cuda()
    torch.cuda.synchronize()
    np.testing.assert_array_equal(device_tensor.cpu().numpy(), expected)
    device_tensor.zero_()
    torch.cuda.synchronize()
    np.testing.assert_array_equal(device_tensor.cpu().numpy(), np.zeros_like(expected))
    zeros = tv.zeros([64], dtype=np.float32, device=0)
    torch.cuda.synchronize()
    np.testing.assert_array_equal(zeros.cpu().numpy(), np.zeros_like(expected))
    print("OP PASS cumm TensorView CUDA allocation, roundtrip and zero", flush=True)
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
    check_geometry()
    print("CUDA native smoke passed", flush=True)


if __name__ == "__main__":
    main()
