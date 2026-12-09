# Windows PyTorch3D CUDA wheel 专项

## 已证实的问题
SindrePy PR #107，Windows 自托管 CI https://github.com/SindreYang/SindrePy/actions/runs/48252405285 ：Torch 2.7.1+cu128 可识别 GPU，历史 release 1.0.0 的 pytorch3d 0.7.8 Windows wheel 安装成功，调用 rasterize_meshes 报 Not compiled with GPU support。历史构建具体漏掉哪项配置未查证，不能归咎于 SindrePy。

## 修复
- 保留现有固定 PyTorch3D 源码（组件配置注明 0.7.9），复用 scripts/build.py 的 MSVC 适配；不为旧 wheel 编造 CUDA 支持。
- 明确 FORCE_CUDA=1、清除禁用 CUDA/扩展的环境变量、检查 CUDA 12.8 Torch / Toolkit / nvcc，验证 _C 原生文件，更新组件缓存键避免重用旧产物。
- 独立自托管 Windows GPU 编译：Python 3.12、Torch 2.7.1、CUDA 12.8、目标 SM86/89/120+PTX，Visual Studio 2022；已有 Toolkit 或隔离 redistributable，不修改系统/训练环境。
- 新建独立运行时环境，在没有编译器及 Toolkit PATH 的条件下验证 wheel 实际 CUDA KNN、naive/binned rasterize_meshes、CPU/GPU 结果与反向传播。统一 wheel 的 native_smoke 也增加真实光栅化。
- 成功后仅保留验收候选 artifact 与 SHA256，不自动发布或覆盖历史 release，不违反当前统一 wheel 发布策略。
- 注册/授权 Windows X64 自托管 GPU Runner 尚需确认；Linux/WSL 或 GitHub 托管不作为本专项后备。单卡成功不等于所有目标架构实机通过。
