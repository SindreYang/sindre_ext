"""在独立 GPU 环境验收统一 wheel，不借用源码树或外部扩展。"""
import importlib
import torch
import sindre_ext


PASSED_COMPONENTS = set()


def mark_pass(component, description):
    """同步 CUDA 后才记录函数测试成功，不接受延迟内核错误。"""
    torch.cuda.synchronize()
    if component in PASSED_COMPONENTS:
        raise RuntimeError(f"Duplicate component success: {component}")
    PASSED_COMPONENTS.add(component)
    print(f"OP PASS {component} {description}", flush=True)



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
    mark_pass("cumesh", "normals and edges")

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
    mark_pass("o_voxel", "coordinate roundtrip")
    mark_pass("flex_gemm", "coordinate roundtrip")

    # simple_knn: 四个单位正方形顶点的三个邻点平方距离均值为 4/3。
    distances = knn.distCUDA2(vertices.contiguous())
    torch.testing.assert_close(distances, torch.full((4,), 4. / 3., device="cuda"), atol=1e-5, rtol=1e-5)
    torch.cuda.synchronize()
    mark_pass("simple_knn", "distance")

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
    mark_pass("nvdiffrast", "rasterize and interpolate backward")




def check_point_cloud():
    """验证核心点云邻域、采样、特征聚合梯度和连通分组。"""
    from sindre_ext import pointops, pointops2, pointgroup_ops

    coords = torch.tensor([[0., 0., 0.], [1., 0., 0.], [4., 0., 0.], [10., 0., 0.]],
                          device="cuda")
    query = torch.tensor([[0.2, 0., 0.], [9.5, 0., 0.]], device="cuda")
    offset = torch.tensor([4], dtype=torch.int32, device="cuda")
    qoffset = torch.tensor([2], dtype=torch.int32, device="cuda")
    for idx, dist in (pointops.knn_query(1, coords, offset, query, qoffset),
                      pointops2.knnquery(1, coords, query, offset, qoffset)):
        torch.testing.assert_close(idx.flatten().long(), torch.tensor([0, 3], device="cuda"))
        torch.testing.assert_close(dist.flatten(), torch.tensor([0.2, 0.5], device="cuda"))
    for sampled in (pointops.farthest_point_sampling(coords, offset, qoffset),
                    pointops2.furthestsampling(coords, offset, qoffset)):
        assert sampled.numel() == 2 and sampled.unique().numel() == 2
        assert sampled.min() >= 0 and sampled.max() < len(coords)
        torch.testing.assert_close(torch.abs(coords[sampled.long()[0], 0] - coords[sampled.long()[1], 0]),
                                   torch.tensor(10., device="cuda"))
    indices = torch.tensor([[0, 2], [2, 1]], device="cuda", dtype=torch.int32)
    for grouping in (pointops.grouping2, pointops2.grouping):
        feat = torch.arange(8, device="cuda", dtype=torch.float32).reshape(4, 2).requires_grad_()
        grouped = grouping(feat, indices)
        torch.testing.assert_close(grouped, feat.detach()[indices.long()])
        grouped.sum().backward()
        torch.testing.assert_close(feat.grad, torch.tensor([[1., 1.], [1., 1.], [2., 2.], [0., 0.]], device="cuda"))
    mark_pass("pointops", "KNN, FPS and grouping backward")
    mark_pass("pointops2", "KNN, FPS and grouping backward")

    # 两个批次坐标重叠也不能跨批次连接；邻域计数从不足容量自动扩展。
    xyz = torch.tensor([[0., 0., 0.], [0.2, 0., 0.], [0., 0., 0.], [0.2, 0., 0.]], device="cuda")
    batches = torch.tensor([0, 0, 1, 1], device="cuda", dtype=torch.int32)
    offsets = torch.tensor([0, 2, 4], device="cuda", dtype=torch.int32)
    # 非默认 stream 验证临时计数器与查询内核的执行顺序。
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(10):
            neighbors, start_len = pointgroup_ops.ballquery_batch_p(xyz, batches, offsets, 0.5, 1)
    stream.synchronize()
    neighbors, start_len = neighbors.cpu(), start_len.cpu()
    torch.testing.assert_close(start_len[:, 1], torch.full((4,), 2, dtype=torch.int32))
    for i, (start, length) in enumerate(start_len.tolist()):
        torch.testing.assert_close(neighbors[start:start + length].sort().values,
                                   torch.tensor([i // 2 * 2, i // 2 * 2 + 1], dtype=torch.int32))
    clusters, cluster_offsets = pointgroup_ops.bfs_cluster(
        torch.ones(4, dtype=torch.int32), neighbors, start_len, 2)
    torch.testing.assert_close(cluster_offsets, torch.tensor([0, 2, 4], dtype=torch.int32))
    torch.testing.assert_close(clusters[:, 1].sort().values, torch.arange(4, dtype=torch.int32))
    mark_pass("pointgroup_ops", "batched ball query, stream and BFS")


def check_graph_and_acceleration():
    """验证图计算原生算子、注意力与量化的数值结果。"""
    from sindre_ext import torch_sparse, torch_cluster, torch_spline_conv, xformers, bitsandbytes

    row = torch.tensor([0, 0, 1], device="cuda")
    col = torch.tensor([0, 1, 1], device="cuda")
    values = torch.tensor([2., 3., 4.], device="cuda", requires_grad=True)
    rhs = torch.tensor([[1., 2.], [3., 4.]], device="cuda", requires_grad=True)
    sparse = torch_sparse.SparseTensor(row=row, col=col, value=values, sparse_sizes=(2, 2))
    out = sparse.matmul(rhs)
    torch.testing.assert_close(out, torch.tensor([[11., 16.], [12., 16.]], device="cuda"))
    out.sum().backward()
    torch.testing.assert_close(values.grad, torch.tensor([3., 7., 7.], device="cuda"))
    torch.testing.assert_close(rhs.grad, torch.tensor([[2., 2.], [7., 7.]], device="cuda"))
    mark_pass("torch_sparse", "native matmul backward")

    points = torch.tensor([[0.], [2.], [5.]], device="cuda")
    queries = torch.tensor([[0.1], [4.9]], device="cuda")
    neighbors = torch_cluster.knn(points, queries, k=1)
    torch.testing.assert_close(neighbors[:, neighbors[0].argsort()],
                               torch.tensor([[0, 1], [0, 2]], device="cuda"))
    mark_pass("torch_cluster", "native KNN")

    pseudo = torch.tensor([[0.25], [0.75]], device="cuda")
    ks = torch.tensor([2], device="cuda", dtype=torch.long)
    opened = torch.tensor([1], device="cuda", dtype=torch.uint8)
    basis, weight_index = torch_spline_conv.spline_basis(pseudo, ks, opened, 1)
    torch.testing.assert_close(basis.sum(dim=1), torch.ones(2, device="cuda"))
    features = torch.tensor([[2.], [4.]], device="cuda", requires_grad=True)
    weights = torch.full((2, 1, 1), 3., device="cuda", requires_grad=True)
    result = torch_spline_conv.spline_weighting(features, weights, basis, weight_index)
    torch.testing.assert_close(result, features.detach() * 3)
    result.sum().backward()
    torch.testing.assert_close(features.grad, torch.full_like(features, 3.))
    # 独立检查权重梯度及 basis 的零步长反传，不能仅检查梯度是否有限。
    expected_weights = torch.zeros_like(weights)
    expected_weights.index_add_(0, weight_index.flatten(),
                                (basis * features.detach()).reshape(-1, 1, 1))
    torch.testing.assert_close(weights.grad, expected_weights)
    pseudo_grad = pseudo.detach().requires_grad_()
    basis_grad, _ = torch_spline_conv.spline_basis(pseudo_grad, ks, opened, 1)
    basis_grad.sum().backward()
    torch.testing.assert_close(pseudo_grad.grad, torch.zeros_like(pseudo_grad))

    # 非连续 basis/index 视图和多输入/输出通道，和普通 PyTorch 参考实现逐项比较。
    basis_view = torch.tensor([[0.75, 0.25], [0.25, 0.75]], device="cuda").t().requires_grad_()
    index_view = torch.tensor([[0, 1], [1, 0]], device="cuda").t()
    assert not basis_view.is_contiguous() and not index_view.is_contiguous()
    x = torch.tensor([[1., 2.], [3., 4.]], device="cuda", requires_grad=True)
    w = torch.arange(8, device="cuda", dtype=torch.float32).reshape(2, 2, 2).requires_grad_()
    actual = torch_spline_conv.spline_weighting(x, w, basis_view, index_view)
    reference = torch.einsum("ei,esio,es->eo", x, w[index_view], basis_view)
    torch.testing.assert_close(actual, reference)
    actual_grads = torch.autograd.grad(actual.sum(), (x, w, basis_view))
    reference_grads = torch.autograd.grad(reference.sum(), (x, w, basis_view))
    for actual_grad, reference_grad in zip(actual_grads, reference_grads):
        torch.testing.assert_close(actual_grad, reference_grad)
    mark_pass("torch_spline_conv", "forward, expanded gradients and strided inputs")

    from xformers import ops as xops
    from xformers.ops.fmha import flash as xf_flash
    import flash_attn
    assert xf_flash._USE_PT_FLASH_ATTN or xf_flash.FLASH_VERSION != flash_attn.__version__
    print("xformers flash backend:", xf_flash.FwOp.NAME, flush=True)
    # 常量输入使注意力结果可精确验证；同时检查真实 CUDA 反向传播。
    q = torch.zeros((1, 16, 2, 32), device="cuda", dtype=torch.float16, requires_grad=True)
    k = torch.zeros_like(q, requires_grad=True)
    v = torch.ones_like(q, requires_grad=True)
    result = xops.memory_efficient_attention(q, k, v)
    torch.testing.assert_close(result, torch.ones_like(result))
    result.float().sum().backward()
    torch.testing.assert_close(v.grad, torch.ones_like(v), atol=2e-3, rtol=2e-3)
    assert q.grad is not None and k.grad is not None
    assert torch.isfinite(q.grad).all() and torch.isfinite(k.grad).all()
    mark_pass("xformers", "memory-efficient attention backward")

    from bitsandbytes import functional as bnbf
    # NF4 精确表示 -1、0、1；避免将量化本身的近似误差当作构建故障。
    original = torch.tensor([-1., 0., 1., 0.], device="cuda").repeat(32)
    packed, state = bnbf.quantize_4bit(original, blocksize=64, quant_type="nf4")
    restored = bnbf.dequantize_4bit(packed, quant_state=state)
    torch.testing.assert_close(restored, original)
    torch.cuda.synchronize()
    mark_pass("bitsandbytes", "NF4 quantization roundtrip")



def check_remaining_components():
    """覆盖此前缺少真实函数验收的六个扩展。"""
    from pointnet2_ops import _ext as pointnet_native
    from pointnet2_ops import pointnet2_utils as pn
    from sindre_ext import vox2seq, pyg_lib, custom_rasterizer
    from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
    from nvdiffrec_render import renderutils as ru

    # 点云采样、邻域与原生 gather 梯度。
    assert pointnet_native.__file__.endswith((".so", ".pyd"))
    xyz = torch.tensor([[[0., 0., 0.], [1., 0., 0.], [3., 0., 0.], [9., 0., 0.]]], device="cuda")
    sampled = pn.furthest_point_sample(xyz, 2)
    assert sampled.is_cuda and sampled.unique().numel() == 2
    torch.testing.assert_close(xyz[0, sampled[0].long(), 0].sort().values,
                               torch.tensor([0., 9.], device="cuda"))
    dist, idx = pn.three_nn(xyz[:, :1].contiguous(), xyz)
    torch.testing.assert_close(dist, torch.tensor([[[0., 1., 3.]]], device="cuda"))
    torch.testing.assert_close(idx.long(), torch.tensor([[[0, 1, 2]]], device="cuda"))
    feat = torch.tensor([[[2., 4., 8., 16.]]], device="cuda", requires_grad=True)
    gathered = pn.gather_operation(feat, torch.tensor([[0, 2, 2]], dtype=torch.int32, device="cuda"))
    torch.testing.assert_close(gathered, torch.tensor([[[2., 8., 8.]]], device="cuda"))
    gathered.sum().backward()
    torch.testing.assert_close(feat.grad, torch.tensor([[[1., 0., 2., 0.]]], device="cuda"))
    torch.cuda.synchronize()
    mark_pass("pointnet2_ops", "FPS, three_nn, gather backward")

    # 体素坐标编解码，同时覆盖坐标排列与两种编码。
    coords = torch.tensor([[0, 0, 0], [1, 2, 3], [31, 7, 9], [1023, 1023, 1023]],
                          dtype=torch.int32, device="cuda")
    for mode in ("z_order", "hilbert"):
        code = vox2seq.encode(coords, permute=[2, 0, 1], mode=mode)
        assert code.is_cuda and code.unique().numel() == len(coords)
        restored = vox2seq.decode(code, permute=[2, 0, 1], mode=mode)
        torch.testing.assert_close(restored.to(torch.int32), coords)
    torch.cuda.synchronize()
    mark_pass("vox2seq", "Morton/Hilbert roundtrip")

    # PyG 的融合采样加法必须执行原生 CUDA dispatch，而非 index_sort 的 Torch 回退。
    left = torch.tensor([[1., 2.], [3., 4.]], device="cuda")
    right = torch.tensor([[10., 20.], [30., 40.]], device="cuda")
    li = torch.tensor([1, 0, 1], device="cuda")
    ri = torch.tensor([0, 1, 1], device="cuda")
    actual = pyg_lib.ops.sampled_add(left, right, li, ri)
    assert actual.is_cuda
    torch.testing.assert_close(actual, left[li] + right[ri])
    torch.cuda.synchronize()
    mark_pass("pyg_lib", "sampled_add")

    # Hunyuan3D 原生光栅化：前景、背景、重心坐标与常量属性插值。
    pos = torch.tensor([[[-.7, -.7, .5, 1.], [.7, -.7, .5, 1.], [0., .7, .5, 1.]]],
                       device="cuda")
    tri = torch.tensor([[0, 1, 2]], dtype=torch.int32, device="cuda")
    fi, bary = custom_rasterizer.rasterize(pos, tri, [32, 32], torch.empty(0, device="cuda"))
    assert fi.is_cuda and bary.is_cuda
    mask = fi > 0
    assert mask.any() and (~mask).any()
    assert (fi[mask] == 1).all()
    torch.testing.assert_close(bary[mask].sum(-1), torch.ones_like(bary[mask].sum(-1)),
                               atol=1e-5, rtol=1e-5)
    col = torch.full((1, 3, 1), .25, device="cuda")
    image = custom_rasterizer.interpolate(col, fi, bary, tri)
    torch.testing.assert_close(image[0][mask], torch.full_like(image[0][mask], .25),
                               atol=1e-5, rtol=1e-5)
    torch.cuda.synchronize()
    mark_pass("custom_rasterizer", "rasterize/interpolate")

    # nvdiffrec 原生变换与纯 Torch 参考值及输入梯度对照。
    points = torch.tensor([[[1., 2., 3.], [-1., 0., 2.]]], device="cuda", requires_grad=True)
    matrix = torch.eye(4, device="cuda").unsqueeze(0)
    matrix[:, :3, 3] = torch.tensor([2., 3., 4.], device="cuda")
    actual = ru.xfm_points(points, matrix, use_python=False)
    reference = ru.xfm_points(points, matrix, use_python=True)
    assert actual.is_cuda
    torch.testing.assert_close(actual, reference)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), points)[0],
                               torch.autograd.grad(reference.sum(), points)[0])
    torch.cuda.synchronize()
    mark_pass("nvdiffrec", "xfm_points and backward")

    # 单个可见 Gaussian 的实际渲染及颜色梯度。
    eye = torch.eye(4, device="cuda")
    settings = GaussianRasterizationSettings(
        image_height=32, image_width=32, tanfovx=1., tanfovy=1.,
        bg=torch.zeros(3, device="cuda"), scale_modifier=1.,
        viewmatrix=eye, projmatrix=eye, sh_degree=0,
        campos=torch.zeros(3, device="cuda"), prefiltered=False, debug=False)
    rasterizer = GaussianRasterizer(settings)
    xyz = torch.tensor([[0., 0., 1.]], device="cuda")
    screen = torch.zeros_like(xyz, requires_grad=True)
    color = torch.tensor([[.8, .2, .1]], device="cuda", requires_grad=True)
    opacity = torch.tensor([[.8]], device="cuda")
    scales = torch.full((1, 3), .15, device="cuda")
    rotations = torch.tensor([[1., 0., 0., 0.]], device="cuda")
    assert rasterizer.markVisible(xyz).all()
    image, radii = rasterizer(xyz, screen, opacity, colors_precomp=color,
                              scales=scales, rotations=rotations)
    assert image.is_cuda and radii.is_cuda and image.shape == (3, 32, 32)
    assert (radii > 0).all() and torch.isfinite(image).all()
    assert image[0].max() > 0
    torch.testing.assert_close(image[1], image[0] * .25, atol=1e-5, rtol=1e-5)
    image.sum().backward()
    assert color.grad is not None and torch.isfinite(color.grad).all()
    assert (color.grad > 0).all()
    torch.cuda.synchronize()
    mark_pass("diff_gaussian_rasterization", "render and backward")


def check_pytorch3d():
    from pytorch3d.ops import knn_points
    from pytorch3d.structures import Meshes
    from pytorch3d.renderer.mesh import rasterize_meshes

    # KNN: 两个查询点的唯一最近邻和精确距离，同时检查梯度。
    query = torch.tensor([[[0.25, 0., 0.], [1.75, 0., 0.]]],
                         device="cuda", requires_grad=True)
    reference = torch.tensor([[[0., 0., 0.], [2., 0., 0.]]], device="cuda")
    result = knn_points(query, reference, K=1)
    assert result.dists.is_cuda and result.idx.is_cuda
    torch.testing.assert_close(result.idx, torch.tensor([[[0], [1]]], device="cuda"))
    torch.testing.assert_close(result.dists, torch.full((1, 2, 1), 0.0625, device="cuda"))
    result.dists.sum().backward()
    torch.testing.assert_close(query.grad, torch.tensor([[[0.5, 0., 0.], [-0.5, 0., 0.]]], device="cuda"))
    torch.cuda.synchronize()

    # 光栅化: 对比 GPU naive、GPU coarse-to-fine 与 CPU 参考可见区域。
    vertices = torch.tensor([[-.7, -.6, 1.], [.7, -.6, 1.], [.05, .72, 1.]],
                            device="cuda", requires_grad=True)
    faces = torch.tensor([[0, 1, 2]], dtype=torch.long, device="cuda")
    mesh = Meshes([vertices], [faces])
    cpu = rasterize_meshes(mesh.cpu(), image_size=32, bin_size=0, faces_per_pixel=1)
    naive = rasterize_meshes(mesh, image_size=32, bin_size=0, faces_per_pixel=1)
    binned = rasterize_meshes(mesh, image_size=32, bin_size=8, max_faces_per_bin=16,
                              faces_per_pixel=1)
    for result in (naive, binned):
        pix, depth, bary, distances = result
        assert all(x.is_cuda for x in result)
        mask = pix >= 0
        assert mask.any() and (~mask).any()
        torch.testing.assert_close(pix.cpu(), cpu[0])
        torch.testing.assert_close(depth[mask], torch.ones_like(depth[mask]))
        torch.testing.assert_close(bary[mask].sum(-1), torch.ones_like(depth[mask]),
                                   atol=1e-5, rtol=1e-5)
        assert torch.isfinite(distances[mask]).all()
    mask = binned[0] >= 0
    binned[1][mask].sum().backward()
    assert vertices.grad is not None and torch.isfinite(vertices.grad).all()
    assert vertices.grad[:, 2].abs().sum() > 0
    torch.cuda.synchronize()
    mark_pass("pytorch3d", "KNN, naive/binned rasterization, CPU/GPU agreement and backward")


def main():
    """校验统一 wheel 中每个登记组件的代表性函数。"""
    PASSED_COMPONENTS.clear()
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
    mark_pass("diso", "DiffMC forward and backward")
    # 真实 CUDA 算子：scatter、KNN、FlashAttention 与稀疏卷积。
    from sindre_ext import torch_scatter, flash_attn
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
    mark_pass("cumm", "TensorView CUDA allocation, roundtrip and zero")
    x = torch.arange(8, device="cuda", dtype=torch.float32).requires_grad_()
    idx = torch.tensor([0,0,0,0,1,1,1,1], device="cuda")
    sums = torch_scatter.scatter_add(x, idx)
    torch.testing.assert_close(sums, torch.tensor([6.,22.],device="cuda"))
    sums.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))
    torch.cuda.synchronize()
    mark_pass("torch_scatter", "scatter_add backward")
    check_pytorch3d()

    q = torch.randn(1,32,2,32,device="cuda",dtype=torch.float16,requires_grad=True)
    y = flash_attn.flash_attn_func(q,q,q)
    assert torch.isfinite(y).all()
    y.float().sum().backward()
    assert torch.isfinite(q.grad).all()
    torch.cuda.synchronize()
    mark_pass("flash_attn", "forward and backward")
    features = torch.randn(2,8,device="cuda",requires_grad=True)
    indices = torch.tensor([[0,1,1,1],[0,1,1,2]], device="cuda",dtype=torch.int32)
    sparse = spconv.SparseConvTensor(features, indices, [4,4,4], 1)
    layer = spconv.SubMConv3d(8,8,3,bias=False).cuda()
    result = layer(sparse).features
    assert result.shape == features.shape and torch.isfinite(result).all()
    result.sum().backward()
    torch.cuda.synchronize()
    assert features.grad is not None and torch.isfinite(features.grad).all()
    mark_pass("spconv", "SubMConv3d backward")
    check_geometry()
    check_graph_and_acceleration()
    check_point_cloud()
    check_remaining_components()
    expected = set(sindre_ext.get_extensions())
    missing = expected - PASSED_COMPONENTS
    unexpected = PASSED_COMPONENTS - expected
    if missing or unexpected:
        raise RuntimeError(f"Function coverage mismatch: missing={sorted(missing)}, unexpected={sorted(unexpected)}")
    print(f"CUDA native smoke passed {len(PASSED_COMPONENTS)}/{len(expected)} components", flush=True)


if __name__ == "__main__":
    main()
