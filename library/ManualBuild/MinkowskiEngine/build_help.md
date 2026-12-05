# MinkowskiEngine 构建说明

当前基线：Python 3.12、Torch 2.7.1、CUDA Toolkit 12.8。使用统一构建入口 `python scripts/build.py --component MinkowskiEngine`。Linux 预先提供 OpenBLAS 开发头文件及库（Ubuntu: libopenblas-dev）。`FORCE_CUDA=1` 强制构建 GPU 版本，`TORCH_CUDA_ARCH_LIST` 由调用者指定，`MINKOWSKI_BLAS` 默认 openblas。不要修改系统 C++ 头文件、卸载已有 Python 包或覆盖用户环境。旧 CUDA 适配保留在仓库源码中，编译与 GPU 运算结果必须实际验证。
