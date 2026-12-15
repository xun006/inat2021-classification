# 实现验证记录

验证日期：2026-12-15。所有新增文件位于 `Experiment/TLFD/`；未修改其他目录的源代码或原始 Q3 文档。

| 验证 | 结果 |
|---|---|
| 9 特征公式、4 种模块组合、同属单物种边界、数值稳定性 | 通过 |
| AUROC / FPR@95TPR / Error AUPRC / AURC 及 ×100 输出 | 通过 |
| 同分 AURC 与穷举随机排序期望一致 | 通过 |
| 训练/校准角色隔离、样本重复与缓存篡改检查 | 通过 |
| 输出越出 TLFD 目录时拒绝写入 | 通过 |
| 逻辑回归合成端到端流程及模型锁定 | 通过 |
| 4/7/6/9 维 TLFD 消融拟合接口 | 通过 |
| MLP 加权训练、865 参数、固定种子复现与 NumPy 推理 | 在独立 CPU PyTorch 环境通过 |

`python -B -m unittest discover -s TLFD/tests -v`：16 项通过，1 项 MLP 测试因当前默认解释器未安装 torch 而跳过。

`D:\Anaconda\envs\minst\python.exe -B -m unittest discover -s TLFD/tests -p test_mlp.py -v`：该项 MLP 测试单独通过（PyTorch 2.4.1+cpu）。因此共有 17 项不同测试完成验证。

`python -B -m TLFD smoke --out TLFD/outputs/synthetic_smoke`：执行成功，产出可检查的模型、开发日志、四指标表、逐样本风险和风险覆盖 CSV，详见 `outputs/synthetic_smoke/SYNTHETIC_ONLY.json`。这些是代码验证用合成数据，不代表真实 C 分类器表现。

正式实验预检发现缺项：

- `Classifier/outputs/C/seed_42/best.pt`。
- 对应 run 的 `config.json`。
- `models/PlantCLEF_Model/PlantCLEF2022_MAE_vit_large_patch16_epoch100.pth`。
- 五个正式图像数据划分目录。
- 默认 Python 环境缺少 torch、torchvision、timm；另一个 CPU PyTorch 环境也缺少 timm。

因此没有运行真实 C 图像前向、真实物种原型构建或正式测试集评价。C 模型加载代码按现有仓库 factory/checkpoint API 对接，但尚未在真实权重和完整依赖环境中验证。README 提供正式服务器运行顺序及输入路径配置方式。
