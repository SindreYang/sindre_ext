"""独立验收已安装的 PyTorch3D CUDA wheel，不允许 CPU 回退。"""
import sys
from pathlib import Path
import torch
import pytorch3d
from pytorch3d import _C
from pytorch3d.ops import knn_points
from pytorch3d.structures import Meshes
from pytorch3d.renderer.mesh import rasterize_meshes


def check_pytorch3d_cuda():
    if not torch.cuda.is_available():
        raise RuntimeError("必须使用真实 CUDA GPU")
    if torch.version.cuda != "12.8" or not torch.__version__.startswith("2.7.1"):
        raise RuntimeError("需要 PyTorch 2.7.1 / CUDA 12.8")
    print("GPU:", torch.cuda.get_device_name(), torch.cuda.get_device_capability(), flush=True)
    print("PyTorch3D:", pytorch3d.__version__, _C.__file__, flush=True)
    assert Path(_C.__file__).suffix in (".pyd", ".so")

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
    print("PASS PyTorch3D CUDA KNN, rasterization, CPU/GPU agreement and backward", flush=True)


if __name__ == "__main__":
    # 专项工作流在独立环境运行：确认原生扩展来自该环境，不是源码或外部安装。
    assert Path(_C.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()), _C.__file__
    check_pytorch3d_cuda()
