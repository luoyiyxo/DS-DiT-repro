# DS-DiT 复现报告（L1：流程复现 + 小规模结果）

> 论文：*Learning to Balance: Decoupled Siamese Diffusion Transformer for Reference-Based Remote Sensing Image Super-Resolution* (ECCV 2026, arXiv:2605.17980)
> 代码：`B1nary-L/DS-DiT`（本地仓库零改动，全部辅助脚本在 `data/tools/`）
> 日期：2026-11-18 ~ 11-19　硬件：**单张 RTX 3090 24 GB**

---

## 1. 目标与结论

**目标（L1）**：在单张 24 GB 显卡上跑通官方代码的全流程——数据准备 → 训练 → 推理 → 评测——并给出可解释的小规模结果，而不是复现论文数值。

**结论**：

1. 全流程已跑通：SECOND ×8，训练 30k 步，200 张测试图推理（40 步 Euler），6 项指标。
2. 相对 bicubic 基线，所有感知指标大幅提升：**LPIPS −66.8%、DISTS −63.8%、MUSIQ +181%**。
3. Autoguidance（AG, ω=1.2）在 30k 模型上进一步提升全部感知指标，同时 PSNR/SSIM 小幅下降——与论文 Tab.3/Tab.5 的趋势一致。
4. 我们的数字与论文 SECOND ×8 **量级接近**（LPIPS 0.220 vs 0.217），但这是 **200 张子集**、训练样本量只有论文的 **2.3%**，**不能等同论文数值**。

---

## 2. 硬约束：为什么原样跑不起来

模型 3.19B 参数（bf16）：

| 项 | 显存 |
|---|---|
| 权重 | 5.94 GiB |
| 梯度 | 5.94 GiB |
| AdamW 状态（2×bf16） | 11.88 GiB |
| **小计** | **23.76 GiB > 24 GB（实际可用 23.56）** |

还没算激活。所以「少喂数据」救不了，必须动优化器/内存。

---

## 3. 为跑通做的 5 项处理（全部在 wrapper，仓库零改动）

`data/tools/train_3090.py` 在运行时 monkey-patch，再 `runpy` 执行原始 `train_sr.py`：

| # | 处理 | 效果 |
|---|---|---|
| 1 | 初始化后 `sd3_state_dict.clear()` | 释放 **3.93 GiB** 死重（原代码泄漏） |
| 2 | `DualJointBlock` 梯度检查点 | 激活 **9.7 → 0.23 GiB** |
| 3 | `torch.optim.Adafactor` 替代 AdamW | 优化器状态 **5.94 GiB → ~50 MB** |
| 4 | 修 Adafactor `eps1`（bf16 默认 0.0078 会让更新冻结），lr 改 2e-3 | 实测步长≈AdamW 5e-5 的 0.45× |
| 5 | batch=1、单卡 DDP | 24 GB 可容纳，峰值 **12.4 GiB** |

**踩过的坑（按顺序）**：

1. `AdamW8bit` 仍要 2 B/param → step() 时 OOM（21.75 GiB）；
2. Adafactor 默认 `eps1=finfo(bf16).eps=0.0078` → 每步只动 ~1e-9，loss 完全不降；
3. `train_sr.py` 的 `sd3_state_dict` 从不释放 → 白占 3.9 GiB；
4. 实验目录序号把 `tee` 提前创建的日志文件算进去 → 目录是 `results/001-dsdit` 而非 `000`。

---

## 4. 数据与训练配置

| 项 | 值 |
|---|---|
| 数据集 | SECOND，官方划分 **2968 train / 1694 test**（与论文一致） |
| 三元组 | `HR=im2`（后时相）、`Ref=im1`（前时相）、`LR_x8`=HR 先 1/8 下采样再 bicubic 回 512 |
| 分辨率 | 512×512，latent 64×64 |
| 训练步数 | 30,000（batch=1，约 10 个 epoch；2968 张/轮） |
| 优化器 | Adafactor（eps1=1e-16），lr **2e-3**，wd 1e-3，grad clip 1.0 |
| 精度 | bf16 |
| 耗时 | **7.9 小时**（1.09 步/秒） |
| 显存峰值 | 12.4 GiB |
| 硬件 | 1×RTX 3090 24 GB |

训练 loss（每 3000 步均值）：

| 区间 | 0–3k | 3–6k | 6–9k | 9–12k | 12–15k | 15–18k | 18–21k | 21–24k | 24–27k | 27–30k |
|---|---|---|---|---|---|---|---|---|---|---|
| loss | 0.2077 | 0.1720 | 0.1694 | 0.1644 | 0.1577 | 0.1522 | 0.1507 | 0.1460 | 0.1376 | **0.1363** |

---

## 5. 结果（200 张测试子集，40 步 Euler）

| 方法 | LPIPS↓ | DISTS↓ | CLIPIQA↑ | MUSIQ↑ | PSNR↑ | SSIM↑ |
|---|---|---|---|---|---|---|
| bicubic（LR 上采样） | 0.6632 | 0.3183 | 0.2216 | 17.96 | 23.63 | 0.5569 |
| DS-DiT 10k | 0.2517 | 0.1310 | 0.4666 | 46.70 | 23.29 | 0.5532 |
| DS-DiT 20k | 0.2343 | 0.1279 | 0.4194 | 45.36 | 24.04 | 0.5812 |
| DS-DiT 30k | 0.2250 | 0.1241 | 0.4664 | 47.76 | **24.07** | **0.5905** |
| **DS-DiT 30k + AG** | **0.2201** | **0.1151** | **0.4930** | **50.55** | 23.87 | 0.5859 |

相对 bicubic（30k+AG）：LPIPS **−66.8%**、DISTS **−63.8%**、CLIPIQA **+122%**、MUSIQ **+181%**、PSNR +0.24 dB、SSIM +0.029。

AG 的增量（30k → 30k+AG）：LPIPS −2.2%、DISTS −7.3%、CLIPIQA +5.7%、MUSIQ +5.8%，PSNR −0.20 dB、SSIM −0.005 —— **感知更好、保真略降**，与论文“ω 增大到一定程度后 PSNR 下降、感知指标上升”的结论一致。

### 与论文 SECOND ×8 的对照

| 指标 | 论文（全量 1694 张） | 本复现（200 张子集） | 差异 |
|---|---|---|---|
| LPIPS | 0.2174 | 0.2201 | +1.2% |
| DISTS | 0.1090 | 0.1151 | +5.6% |
| CLIPIQA | 0.4698 | 0.4930 | +4.9% |
| MUSIQ | 49.04 | 50.55 | +3.1% |
| PSNR | 24.70（Tab.4） | 23.87 | −3.4% |
| SSIM | 0.6005（Tab.4） | 0.5859 | −2.4% |
| FID | 15.87 | 未测 | — |

感知类指标略好、保真类指标略差，是 AG 放大参考纹理的典型表现；FID 需要更大样本与统一协议，本次未做。

### 可视化

- `data/reports/l1_grid.png`：3 个样本 × 7 列（LR | Ref | 10k | 20k | 30k | 30k+AG | HR）
- `data/reports/preview_10k.png`：单样本四联图

---

## 6. 复现中发现的代码问题（建议反馈作者）

1. **内存泄漏**：`train_sr.py:151-161` 的 `sd3_state_dict` 初始化后从未释放，白占 **3.9 GiB**（4×A100 上无感，24 GB 卡上致命）。
2. **推理端不做 resize**：`dataset_sr.py` / `infer_sr.py` 都不上采样 LR，`--image_size` 参数未被使用；若 LR 目录放 64×64 原图，会在 pos_embed 相加处报错，且 `infer_sr.py` 的 `try/except` 会**静默跳过所有图**，得到空目录。
3. **脚本与论文不一致**：`run_train.sh` 写 85k 步（论文 80k）；`run_infer.sh` 默认 `autog=0`，而论文主表/Tab.3/Tab.5 均开启 AG。
4. **实验目录序号**：`experiment_index = len(glob(results/*))` 会把 `tee` 提前创建的日志算进去，目录名从 001 开始。
5. `requirements..txt` 文件名多一个点；其中 `tensorflow/diffusers/timm/torchprofile` 实际未被 import。

---

## 7. 产物清单

```text
data/tools/prepare_second.py     # SECOND → 三元组（HR/Ref/LR_x8）
data/tools/train_3090.py         # 24GB 单卡训练 wrapper（优化器/检查点/释放 dict）
data/tools/overnight_20k.sh      # 过夜启动脚本
data/tools/after_training.sh     # 训练完自动推理（守望）
data/tools/make_subset.py        # 200 张测试子集（软链）
data/tools/eval_metrics.py       # LPIPS/DISTS/CLIPIQA/MUSIQ/PSNR/SSIM
data/tools/make_grid.py          # 对比拼图
results/001-dsdit/checkpoints/   # 5k/10k/15k/20k/25k/30k（各 6.1 GB）
preset/output/{10k,20k,30k}_noag, 30k_ag   # 各 200 张 512²
results/train_30000_lr2e-3.log   # 训练日志
results/metrics.log              # 指标原始输出
data/reports/l1_grid.png         # 对比图
```

---

## 8. 局限与下一步

**局限**：

- 只跑了 SECOND ×8 一个设置；FUSU / CNAM / Real-RefRSSRD、×16 均未做；
- 训练样本量 = 论文的 2.3%（30k×1 vs 80k×16），batch=1；
- 评测用 200 张子集，未做 FID；指标实现与论文可能不完全一致；
- 消融（M³-DiT / 无 PLW / Variant A/B）需要改模型结构，本次未做。

**下一步（按性价比排序）**：

1. 用现有 ckpt 在**全量 1694 张**上推理 + FID（约 6–9 小时，可过夜）；
2. 生成 `--scale 16` 数据并训练第二个设置，验证 ×16 趋势；
3. 若追求论文数值：租 4×A100 80G 按论文配置训练 80k 步（约 21 h/设置），或向作者索取权重。
