# C 组 TLFD：可插拔方法实现

本目录仅实现 Q3 文档的 TLFD 方法。默认教师为 **C / PlantCLEF-MAE / QKV LoRA+Head / CE / seed 42 / best.pt**。不训练分类器，不实现或运行 MSP、DOCTOR、pNorm 等独立后处理基线，不实现 ConfidNet、Rel-U 或其他对比检测器。DOCTOR/pNorm 只作为文档中 TLFD 的内部标量特征。

所有新增代码、配置、缓存、原型、训练日志、结果均限定在 `TLFD/` 内。已有 `Classifier/model.py`、`Classifier/checkpoint.py` 和确定性图像变换仅以只读方式复用；导入时关闭外部字节码写入。CLI 输出路径经解析后若越出本目录（包括符号链接）立即拒绝。现有输出目录拒绝覆盖。请从仓库根目录执行示例，或从任意目录使用 `python -B /path/to/Experiment/TLFD/run.py ...`。

## 方法模块与文件

| 文件 | 对应方法 / 功能 | 可插拔方式 |
|---|---|---|
| `teacher.py` | C 组教师恢复；独立冻结原型编码器 | `prototype_encoder=pretrained/classifier_c` |
| `taxonomy.py` | 物种类别映射 → 完整谱系限定的属/科 ID | 类别映射为输入，不使用图像真值计算推理特征 |
| `features.py` | Global / Taxonomy / Prototype 三个特征模块 | `REGISTRY`、`register()`、`FeaturePipeline(groups=...)` |
| `detectors.py` | 标准化、加权逻辑回归或 32→16 小 MLP | `DETECTORS`；`--detector logistic/mlp` |
| `workflow.py` | 原型构建、特征导出、拟合、锁定与评价 | 分阶段执行；缓存可重复用于开发 |
| `data.py` | 五个 ImageFolder 数据划分与泄漏审计 | 检查样本键、硬链接/物理文件身份 |
| `metrics.py` | 图中四项指标与结果输出 | 统一错误正类、风险方向和 ×100 |
| `common.py` | 输出目录限制、SHA256、manifest | 校验模型/原型/缓存身份 |
| `cli.py` / `__main__.py` / `run.py` | 命令行入口 | `doctor/audit/prototypes/export/fit/evaluate/smoke` |
| `config_c.json` | C 模型路径和固定开发协议 | 路径相对配置文件解析 |
| `run_development.sh` / `run_final.sh` | Linux 开发 / 最终测试脚本 | 通过环境变量指定路径与设备 |
| `tests/test_tlfd.py` / `tests/test_mlp.py` | 公式、指标、隔离、端到端、MLP 验证 | `unittest`，测试临时文件也在本目录 |
| `synthetic.py` | 小规模合成数据验证 | `smoke`，结果明确标记 synthetic_only |
| `inspect_design.py` | 只读检查 DOCX 文本与公式的开发工具 | 不用于正式训练 |

## 严格对应文档的 9 个特征

预测 `ŷ=argmax(z)`，`p=softmax(z)`，固定温度 1。

| 模块 | 列名 | 定义 |
|---|---|---|
| Global | `logit_margin` | `z_(1)-z_(2)` |
| Global | `entropy` | `-Σ p log p` |
| Global | `doctor_collision` | **`Σ p²`**，按方法部分公式，不转换成独立 DOCTOR 风险 |
| Global | `pnorm_max` | `max((z-mean(z))/norm_p(z-mean(z)))`，默认固定 p=2 |
| Taxonomy | `top2_same_genus` | 前两候选同属指示 |
| Taxonomy | `genus_competing_mass` | 预测属中除预测种外的概率和 |
| Taxonomy | `family_competing_mass` | 预测科中除预测种外的概率和（包含同属竞争） |
| Prototype | `predicted_prototype_cosine` | 文档 `d_pred=cos(h, μ_ŷ)`，不是 `1-cos` |
| Prototype | `same_genus_prototype_margin` | `cos(h,μ_ŷ)-max_same_genus_except_ŷ cos(h,μ_j)` |

空竞争集合约定：预测属仅有一个物种时，`same_genus_prototype_margin=0`，保持 9 维，不额外新增有效性特征。该值是预先固定的缺省定义；未来若改定义，必须重新提取和拟合。零范数特征/原型拒绝处理；均匀 logits 的 pNorm 特征为 0。类别同分按类别索引稳定排序，与 argmax 的预测一致。

默认原型空间采用**原始冻结 PlantCLEF-MAE**，对应文档复用 Q2 原型的设定；本实现为保证来源身份，可从 `classifier_train` 重建同定义原型。每种先对原始 embedding 求均值，再 L2 归一化；推理图像同样由这个冻结原始编码器提取 `h(x)`，不与 C 微调 embedding 混用。此默认设置需要 C 分类器与原始 MAE 两次前向，原型距离还需乘以类别原型矩阵，完整成本须计入，不能仅按检测头参数声称总推理成本很低。

可选 `prototype_encoder=classifier_c` 在冻结 C 的特征空间重建原型，可共享一次前向；这是**明确的实现变体**，不能将原始 MAE 原型直接塞入 C 空间。模式会写入 provenance，混用被拒绝。当前没有导入缺乏编码器元数据的旧原型文件的快捷通道。

逻辑回归是默认检测器：4/7/6/9 维输入 → 单风险 logit，误差正类权重 `α=N_correct/N_error`（仅由 detector_train 估计），使用 sklearn 的加权 logistic loss 和 L2 正则。预设 C 网格由 calibration Error-AUPRC 选择。MLP 为 `input→32→16→1`、ReLU、加权 BCEWithLogitsLoss，AdamW；以 calibration Error-AUPRC 早停。默认 Full 的逻辑回归有 10 个参数，MLP 有 865 个参数。标准化只拟合 detector_train，常数列 scale=1。

加权 BCE 训练的输出用于风险排序；没有额外概率校准步骤，不应直接把输出宣称为校准后的实际错误概率。

## 数据与身份检查

| 划分 | 用途 | 预期张数 |
|---|---|---:|
| classifier_train | 构建类别原型 | 956507 |
| classifier_val | 仅既有 C 选模；不训练 TLFD | 42710 |
| detector_train | 训练 TLFD 与标准化 | 128130 |
| detector_calibration | 超参数 / epoch 选择 | 21355 |
| official_val | 锁定后的最终评价 | 42710 |

预检要求 C checkpoint 配置、类别映射和 MAE 初始化 SHA256 一致；有 history.jsonl 时核对 best.pt 的最佳 validation epoch，无历史文件则记录未核实，不伪称已验证。

旧版 checkpoint 或对应 `config.json` 缺少 `initialization` 时，加载器先核对 checkpoint 的 `pretrained_sha256` / `initialization_id` 与当前 MAE 文件，再仅在内存补充 `plantclef`，并输出 `[compat]` 提示、记录 `metadata_backfilled`。原始权重及配置不改写。缺失/不一致的哈希、显式记录的其他初始化以及其他 C 组配置冲突仍会拒绝加载。

若之前已显示 `Completed audit`，随后因上述缺字段报错，更新代码后保留现有审计目录，直接从下文逐步命令的 `prototypes` 阶段继续；不要重新运行会再次创建审计目录的完整开发脚本。

`audit` 只扫描文件元信息，不解码 official_val 图像、不生成它的模型输出，也不使用它选参数。检测跨划分同名样本和 inode/hardlink；**不能替代内容去重或观察记录/植株分组审计**，这些元数据目前未提供。数据指纹、原型身份和特征定义全部绑定到缓存和检测器。官方测试图像特征导出需要已有锁定模型及显式标志；`fit` 不接受 official_val 缓存。

## 开发运行

先在已有机器学习环境中安装缺少的 `requirements.txt` 依赖；PyTorch/torchvision 使用匹配 CUDA 的版本。不要在未配置 GPU 的本机声称开始了正式训练。

```bash
python -B -m TLFD doctor --config TLFD/config_c.json
bash TLFD/run_development.sh
```

脚本仅运行 Full 逻辑回归，不自动启动消融或其他实验。若服务器模型位置不同，修改 `TLFD/config_c.json` 内的输入路径。指定其他配置时，建议保持配置也在本目录，并使用独立输出目录。Windows 用以下逐步命令（device 可用 cpu，但 ViT-L 全量计算会很慢）：

```bash
python -B -m TLFD audit --config TLFD/config_c.json --out TLFD/outputs/classifier_c_seed42/audit
python -B -m TLFD prototypes --config TLFD/config_c.json --audit TLFD/outputs/classifier_c_seed42/audit/audit.json --out TLFD/outputs/classifier_c_seed42/prototypes --device cuda --batch-size 16 --workers 8
python -B -m TLFD export --config TLFD/config_c.json --audit TLFD/outputs/classifier_c_seed42/audit/audit.json --prototypes TLFD/outputs/classifier_c_seed42/prototypes --split detector_train --out TLFD/outputs/classifier_c_seed42/cache/detector_train --device cuda --batch-size 16
python -B -m TLFD export --config TLFD/config_c.json --audit TLFD/outputs/classifier_c_seed42/audit/audit.json --prototypes TLFD/outputs/classifier_c_seed42/prototypes --split detector_calibration --out TLFD/outputs/classifier_c_seed42/cache/detector_calibration --device cuda --batch-size 16
python -B -m TLFD fit --config TLFD/config_c.json --train-cache TLFD/outputs/classifier_c_seed42/cache/detector_train --calibration-cache TLFD/outputs/classifier_c_seed42/cache/detector_calibration --out TLFD/outputs/classifier_c_seed42/full_logistic_seed0 --variant full --detector logistic --seed 0
```

缓存只保存 9 维特征和样本预测，不保存 N×4271 全量 logits/embedding。提取使用确定性中心裁剪，不实现文档中可选 TTA，避免改变当前 9 特征主方法。

## 插拔模块（按需使用，不自动执行消融）

`fit --variant` 支持 `global`（4维）、`global_taxonomy`（7维）、`global_prototype`（6维）、`full`（9维），从完整缓存选择列。只有需要消融时才运行相应命令，各输出目录须独立。检测器选择 `--detector mlp`，配置中的 `detectors.mlp` 控制超参数。

若完全不需要原型模块，可在导出时指定 `--groups global taxonomy`，省略 `--prototypes`，随后只使用兼容的 variant；缺列会拒绝拟合。Python API 通过 `register('module_name')` 注册带 `names`、`compute(context)` 的类，可替换/扩展特征模块；默认公式不变。默认四个 variant 在 `VARIANTS` 中声明，增加新模块须显式定义对应 variant，不会悄然纳入 Full。

## 最终评价及四项指标

先根据开发集确定 detector、variant、seed 与模型文件。确认锁定后运行：

```bash
bash TLFD/run_final.sh
```

等价最后一步是：

```bash
python -B -m TLFD evaluate --cache TLFD/outputs/classifier_c_seed42/cache/official_val --model TLFD/outputs/classifier_c_seed42/full_logistic_seed0/model.json --out TLFD/outputs/classifier_c_seed42/final --allow-official-val
```

`run_final.sh` 包含此步骤之前的 official_val 特征导出，导出要求 `--model ... --allow-official-val`。该缓存绑定锁定模型哈希，不能导出后换模型选优。为另一个预先确定模型做评价时须使用独立导出/结果目录，不能按测试结果选 seed。该限制是协议保护，不是用户可自由更名缓存绕过的盲测保证。

四项表头严格按图片顺序：

| AUROC ↑ *100 | FPR@95TPR ↓ *100 | Error AUPRC ↑ *100 | AURC ↓ *100 |
|---|---|---|---|
| ROC面积 | 95%错误召回时正确样本误报比例 | 错误正类 Average Precision | 选择性风险的覆盖平均 |

错误标签=`1[prediction!=target]`；TLFD风险越大越可能错。FPR 的 TPR **以错误为正类**，和使用“正确正类”的论文定义不能直接混比。FPR使用ROC线性插值；Error AUPRC 使用 sklearn 非插值AP；AURC 为 coverage=1/N..1 的平均risk，同风险分数按组内随机排列的期望处理。全部四项仅在表格乘100一次，AURC也乘100，未使用常见但不同的 ×1000。

输出：`model.json`（权重/标准化/特征列/身份）、`training_history.json`、`metrics.json`（原始0–1数值与×100数值并存）、`metrics.csv`、`metrics.md`、`predictions.csv`、`risk_coverage.csv`、`evaluation_manifest.json`。拟合目录的 metrics 是**开发结果**；正式最终结果在 `final/`，另附 Accuracy、错误比例等上下文，但主表只列图中四项。

## 本地实现验证

```bash
python -B -m unittest discover -s TLFD/tests -v
python -B -m TLFD smoke --out TLFD/outputs/synthetic_smoke
```

合成 smoke 走真实特征提取函数、开发缓存、标准化、加权逻辑回归、模型锁定、独立合成测试集和最终指标输出。它**不加载真实 C 权重，也不是植物识别成绩**。当前机器缺少正式 C/MAE 权重及五个图像划分，不能完成真实 C 组训练；请用 `doctor` 获取具体缺项。MLP 测试在有 torch 的解释器运行，无 torch 会明确跳过。
