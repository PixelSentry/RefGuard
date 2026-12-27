# RefGuard 中文使用说明

[English](README.md) · [模型结构](docs/method.md) · [评测协议](docs/evaluation.md)

RefGuard 从同一类别的四张正常图像建立参考库。每张待检图像输出一个图像级异常分数、一张像素级异常图，以及第二次编码选中的位置。骨干网络全程冻结。

## 先在 CPU 上检查安装

在项目根目录执行以下命令。小模型使用随机参数和合成图像，无需数据集和预训练权重。

```bash
python -m pip install -e ".[test]"
python tools/smoke_test.py
python -m pytest -q
```

## 四张正常参考图和一张待检图

准备带四个寄存器的 DINOv2 ViT-g/14 权重，存到 `checkpoints/`。脚本只读取指定的本地文件。下例用一行命令，方便在 Windows PowerShell 中运行。

```powershell
python demo/image_demo.py configs/refguard/refguard_g14_4shot.py query.png --checkpoint checkpoints/dinov2_vitg14_reg4_pretrain.pth --references normal1.png normal2.png normal3.png normal4.png --device cuda
```

- `work_dirs/demo/result.json` 保存图像异常分数。部署阈值需要另行标定。
- `heatmap.npy` 保存 672 × 672 原始浮点热图。`preview.png` 仅用于查看。
- `sites.npy` 保存 288 个补采样位置。图像分数只使用原始网格。

## 论文对应关系

| 任务 | 入口 |
| --- | --- |
| 读取默认配置 | [refguard_g14_4shot.py](configs/refguard/refguard_g14_4shot.py) |
| 四张图建库与查询 | [refguard.py](refguard/models/detectors/refguard.py) |
| 提取双层特征与选择性重编码 | [dinov2.py](refguard/models/backbones/dinov2.py) |
| 跨参考残差、INT8 匹配和图像评分 | [retrieval.py](refguard/models/task_modules/retrieval.py) |
| 位移探针和局部响应加权 | [probes.py](refguard/models/task_modules/probes.py) |
| 按覆盖率融合两张网格 | [patch_head.py](refguard/models/dense_heads/patch_head.py) |
| 按论文划分评测 | [test.py](tools/test.py) · [参考图清单](configs/refguard/supports.json) |

原稿报告 40 类等权平均图像 AUROC 97.70%、像素 AP 56.88%。使用原始存档的 160 组预测复算图像和像素指标，最大绝对误差小于 1e-12 个百分点。重构后的模型尚未完整重跑 40 类推理，原稿中的 CUDA 计时不适用于本版的分块检索实现。
