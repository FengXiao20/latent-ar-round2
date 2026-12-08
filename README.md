# LATENT-AR Round2 —— 双轮修订实验线（归档：128 维上判负）

![JEPA](https://img.shields.io/badge/Tag-JEPA-blue) ![Latent-Space-Prediction](https://img.shields.io/badge/Tag-Latent--Space--Prediction-blueviolet) ![CPU--Training](https://img.shields.io/badge/Tag-CPU--Training-green) ![AI--Alignment](https://img.shields.io/badge/Tag-AI--Alignment-orange) ![Mixture--of--Vector--Experts](https://img.shields.io/badge/Tag-Mixture--of--Vector--Experts-red) ![Negative-Result](https://img.shields.io/badge/Tag-Negative--Result-grey)

> 这是 LATENT-AR 的**实验支线存档**：Recurrent Depth（双轮修订）思路——共享块出
> q1，ctx⊕q1 再进同一块出修订向量 q2，q1 置信度低才触发二轮。
> 正路主线（q1-only，不含本支线）在 [latent-ar](https://github.com/FengXiao20/latent-ar)。

## 判决：在 128 维小模型上是伪需求（三柱定罪）

| # | 证据 |
|---|---|
| 1 | **纯 q1 对照更好**：同 seed 同数据同 2000 步预算，唯一砍 round2——val top1 16.7% vs 15.1%、top5 23.9% vs 21.5%、cos 0.6732 vs 0.7145，三指标全显著改善 |
| 2 | **动态预算从未省到算力**：相对置信度阈值 1.2 下，2000 步触发率 93-100%，8000 步仍 57.2%（预登记目标 <20%） |
| 3 | **无修订增益**：CE2≈CE1，r3 反常的 train(13.3%)<val(15.1%) 症状在 q1-only 消失——那是 round2 梯度干扰共享核心的痕迹 |

**适用域警告：此判决只在 128 维/4 层小模型上成立。** 上大模型后 Recurrent Depth
需用同样单变量对照法重新验证——文献中 recurrent depth 随容量开始挣饭吃。

## 版本账本

| 版本 | 配置 | val top1 | 触发率 |
|---|---|---|---|
| r3 | 四需求重构（round2 全开） | 15.1% | 93-100% |
| r3.1 | F1 相对置信度 / F2 消冗余 / F3 逆词频 / F4 重复惩罚 / F5 残差 | 7.4% | 76.7%（F3 净负优化，双目标双输） |
| r3.2 | IDF_POW=0 关 F3 + 8000 步 | 17.3% | 57.2% |
| q1 对照 | 唯一砍 round2 的单变量 | 16.7% | 0%（恒） |

## 文件清单

- `latent_ar_r3.py` —— **RecurrentAR（round2+F5 残差）实现所在地**，含 train/evaluate/rollout/re_eval 四入口
- `latent_ar_q1_ctrl.py` —— 判决实验：2000 步纯 q1 对照（唯一变量=砍 round2）
- `explorer_bucket.py` —— Explorer 课程采样类（Req4，Δacc+λ/√visits−μ·repeat）
- 产物：`latent_ar_r32_ckpt.pth`（r3.2 最优）+ `latent_ar_q1_ckpt.pth`（对照）+ 全部 eval/train json + 训练日志（train_r3/r31/r32/q1.log）
- 依赖链：`latent_ar.py` / `l4_decode.py` / `sp_jepa.py` + 冻结权重与语料（随仓库附带）

## 运行

```bash
python3 latent_ar_r3.py eval          # 加载 r3.2 ckpt 复评 + rollout（约 1 分钟）
python3 latent_ar_q1_ctrl.py          # 2000 步对照复现（约 9 分钟）
```

## 归档理由

实验判负 ≠ 代码删除。留下：① 大模型上重验双轮修订的现成对照框架；②
F1-F5 五项修复的实现（残差连接、相对置信度、重复惩罚在正路 r4 仍有 F4 在用）；
③ 完整判决链——下次有人提议"加个二轮修订"，从这里开始读。
