# -*- coding: utf-8 -*-
"""latent_ar_r3.py —— LATENT-AR r3：按 GPT-6.2Astra 四需求重构（2026-12-07）

Req1a 数据切分：按整篇文档（\n\n 分段）划分 train/val，窗口不跨集，杜绝泄露
Req1b Loss：废弃回归对齐。冻结训练集去重文本向量库 E 当分类头，
      logits = cos(q, E)/τ → CrossEntropy(span 类别 id)，梯度进 LatentAR 块
Req2  推理：argmax → 温度 Top-k 采样；监控 top5(id+prob)、E 库 EffRank、
      验证集预测词频 Top-10 vs 真实词频
Req3  双轮修订（Recurrent Depth）：共享块出 q1；ctx⊕q1 再进同一块出 q2；
      训练双轮都监督；推理看 q1 置信度（top1−top2 概率差）<0.2 才触发二轮

r3.1 修复轮（2026-12-07 TA 转单，凌晨）：
F1 动态预算：绝对差值 → 相对比例 top1/(top2+1e-9) < 1.2，看触发率能否 <20%
F2 消冗余：round2 直接收 q1 末帧，不再重复调 round1
F3 类别权重：ce_loss 加逆词频权重（w=1/√count，均值归一；纯 1/count 方差过
   大易训崩，用平方根软化，TA 可改 IDF_POW=1.0 拿纯逆词频）
F4 rollout 重复惩罚：近 3 步生成过的 id 相似度除以 REP_PEN=2.0
F5 残差连接：q2 = normalize(q1 + Δ)，Δ 由共享块出——学修正量而非重学

口径说明：E 库实际 17836 条（Astra 大人估的 1.2 万为量级数）；
τ_loss=0.07（CLIP 惯例）、τ_sample=0.5、top-k=5、conf 比例阈值 1.2。
"""
import json, os, random, time
import torch
import torch.nn as nn
import torch.nn.functional as F
from latent_ar import (LatentAR, build_spans, encode_spans, CORPUS, CKPT,
                       SEQ, D_MODEL, LAYERS, HEADS, _try_lock)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_CKPT = os.path.join(HERE, "latent_ar_r32_ckpt.pth")
OUT_EVAL = os.path.join(HERE, "latent_ar_r32_eval.json")
OUT_TRAIN = os.path.join(HERE, "latent_ar_r32_train.json")

TAU_LOSS = 0.07      # Req1b CE 温度
TAU_SAMPLE = 0.5     # Req2.1 采样温度
TOPK = 5             # Req2.1 Top-k 宽度
CONF_RATIO = 1.2     # F1：相对置信度阈值 top1/(top2+1e-9) < 1.2 触发二轮
IDF_POW = 0.0        # r3.2：归零关掉 F3（TA 12-07 01:07 转单），1/cnt^0=全 1 权重
REP_PEN = 2.0        # F4：重复惩罚强度
REP_WIN = 3          # F4：回看窗口（近 3 步）
BATCH, LR, STEPS = 16, 3e-4, 8000   # r3.2：步数 ×4
N_VAL_EVAL = 1000    # teacher-forced 验证样本数


# ---------- Req1a：整篇文档切分 ----------
def doc_split(text, val_frac=0.10, seed=42):
    docs = text.split("\n\n")
    rng = random.Random(seed)
    ids = list(range(len(docs)))
    rng.shuffle(ids)
    n_val = int(len(docs) * val_frac)
    val_ids = set(ids[:n_val])
    tr = [d for i, d in enumerate(docs) if i not in val_ids]
    va = [d for i, d in enumerate(docs) if i in val_ids]
    return "\n\n".join(tr), "\n\n".join(va), len(docs), n_val


# ---------- Req1b：冻结 E 库（训练集去重 span 文本 → 向量） ----------
def build_library(dec, train_spans):
    uniq = sorted(set(train_spans))               # 排序保证确定性
    lat = encode_spans(dec, uniq)                 # (V, d) 已归一化（encode_spans 输出）
    E = lat.detach().clone()                      # 冻结：纯数据张量，无梯度
    uid = {s: i for i, s in enumerate(uniq)}
    return E, uniq, uid


# ---------- Req3 + F5：双轮修订（共享块 + 残差连接） ----------
class RecurrentAR(nn.Module):
    """第一轮 q1 = core(ctx)；第二轮 q2 = normalize(q1 + Δ)（残差：Δ 是修正量），
    Δ 由 ctx⊕q1 末帧过同一个 core 得出。"""
    def __init__(self):
        super().__init__()
        self.core = LatentAR(d=D_MODEL, layers=LAYERS, heads=HEADS, seq=SEQ + 1)

    def round1(self, ctx):
        """ctx (B,T,d) → q1 (B,T,d)：各位置的下一 span 预测。"""
        return self.core(ctx)

    def round2(self, ctx, q1_last):
        """F2：直收 q1 末帧 (B,d)，不重算 round1。返回修订向量 q2 (B,d)。"""
        z2 = torch.cat([ctx, q1_last.unsqueeze(1)], dim=1)     # (B, T+1, d)
        delta = self.core(z2)[:, -1, :]
        return F.normalize(q1_last + delta, dim=-1)             # F5 残差


def class_weights(tr_spans, uid_map):
    """F3：逆词频类别权重 w = 1/count^IDF_POW，均值归一到 1。"""
    from collections import Counter
    cnt = Counter(tr_spans)
    w = torch.tensor([1.0 / (cnt[t] ** IDF_POW) for t in sorted(cnt)])
    w = w / w.mean()
    return w


def ce_loss(q, E, labels, weight=None):
    """q (N,d) 归一化；labels (N,) 类 id（-1 忽略）。logits=cos(q,E)/τ。F3 带权重。"""
    logits = q @ E.T / TAU_LOSS
    return F.cross_entropy(logits, labels, weight=weight, ignore_index=-1)


# ---------- Req2.2：监控 ----------
def eff_rank(E):
    """E (V,d) 协方差矩阵的有效秩：exp(谱熵)。"""
    z = E - E.mean(0, keepdim=True)
    cov = (z.T @ z) / z.size(0)
    eig = torch.linalg.eigvalsh(cov).clamp_min(0)
    p = eig / eig.sum()
    return float(torch.exp(-(p * (p + 1e-12).log()).sum()).item())


def topk_probs(q, E, k=5):
    logits = q @ E.T / TAU_SAMPLE
    probs = F.softmax(logits, dim=-1)
    v, i = probs.topk(k, dim=-1)
    return i, v


# ---------- 训练 ----------
def train():
    lock = _try_lock("train_r3")
    if lock is None:
        return
    try:
        _train_body()
    finally:
        os.remove(lock)


def _train_body():
    t0 = time.time()
    torch.manual_seed(42)
    text = open(CORPUS, encoding="utf-8").read()
    tr_text, va_text, n_docs, n_val_docs = doc_split(text)
    print(f"[r3] docs={n_docs} val_docs={n_val_docs} train_chars={len(tr_text)} "
          f"val_chars={len(va_text)}", flush=True)

    tr_spans = build_spans(tr_text)
    va_spans = build_spans(va_text)
    print(f"[r3] spans tr={len(tr_spans)} va={len(va_spans)}（文档级切分，无跨集窗口）",
          flush=True)

    from l4_decode import RetrievalDecoder
    dec = RetrievalDecoder(CKPT, CORPUS, use_cache=False)
    tr_lat = encode_spans(dec, tr_spans)
    va_lat = encode_spans(dec, va_spans)
    E, uniq_texts, uid_map = build_library(dec, tr_spans)
    cw = class_weights(tr_spans, uid_map)                       # F3 逆词频权重
    print(f"[r3.1] E library V={len(uniq_texts)} frozen, EffRank={eff_rank(E):.1f} "
          f"idf_pow={IDF_POW} ({time.time()-t0:.0f}s", flush=True)

    uid_arr = torch.tensor([uid_map[s] for s in tr_spans])   # 训练位置→类 id
    va_uid_arr = torch.tensor([uid_map.get(s, -1) for s in va_spans])  # -1=文本未见过

    model = RecurrentAR()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.1)
    N = tr_lat.size(0)
    rng = torch.Generator().manual_seed(9)
    for step in range(1, STEPS + 1):
        idx = torch.randint(0, N - SEQ - 1, (BATCH,), generator=rng)
        z = tr_lat[idx.unsqueeze(1) + torch.arange(SEQ + 1)]   # (B, SEQ+1, d)
        x_seq = z[:, :-1, :]
        y_lab = uid_arr[idx.unsqueeze(1) + torch.arange(1, SEQ + 1)]  # (B,SEQ) 各位置真值
        q1 = model.round1(x_seq)
        loss1 = ce_loss(q1.reshape(-1, D_MODEL), E, y_lab.reshape(-1), weight=cw)
        q2 = model.round2(x_seq, q1[:, -1, :])                 # F2：直传 q1 末帧
        loss2 = ce_loss(q2, E, uid_arr[idx + SEQ], weight=cw)   # 末位置修订监督
        loss = loss1 + loss2
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0:
            print(f"  step {step:4d} CE1={float(loss1):.4f} CE2={float(loss2):.4f} "
                  f"{time.time()-t0:.0f}s", flush=True)

    torch.save({"model_state": model.state_dict(),
                "meta": {"tau_loss": TAU_LOSS, "tau_sample": TAU_SAMPLE,
                         "topk": TOPK, "conf_ratio": CONF_RATIO, "V_E": len(uniq_texts),
                         "idf_pow": IDF_POW, "rep_pen": REP_PEN, "rep_win": REP_WIN,
                         "doc_split": "val_frac=0.10 seed=42 sep=\\n\\n",
                         "steps": STEPS}}, OUT_CKPT)

    ev = evaluate(model, E, va_lat, va_spans, va_uid_arr, uniq_texts, t0)
    tr = evaluate(model, E, tr_lat[:20000], tr_spans[:20000], uid_arr[:20000],
                  uniq_texts, t0, tag="train_head")
    out = {"val": ev, "train_head": tr,
           "E_V": len(uniq_texts), "E_eff_rank": round(eff_rank(E), 2),
           "steps": STEPS, "elapsed_s": round(time.time() - t0, 1)}
    json.dump(out, open(OUT_TRAIN, "w"), ensure_ascii=False, indent=1)
    print("[r3] saved", OUT_TRAIN, flush=True)


# ---------- Req2.2 监控 + Req3 动态预算评估 ----------
def evaluate(model, E, lat, spans, uid_arr, uniq_texts, t0, tag="val",
             n_samples=N_VAL_EVAL):
    from collections import Counter
    B = 128
    n = min(n_samples, lat.size(0) - SEQ - 2)
    gen = torch.Generator().manual_seed(7)
    order = torch.randperm(lat.size(0) - SEQ - 1, generator=gen)[:n]
    top1_hit = top5_hit = idx_hit = n_round2 = 0
    cos_d = 0.0
    pred_texts, true_texts, confs = [], [], []
    examples = []
    with torch.no_grad():
        for lo in range(0, n, B):
            chunk = order[lo:lo + B]
            x = lat[chunk.unsqueeze(1) + torch.arange(SEQ)]
            truth_vec = lat[chunk + SEQ]
            q1 = model.round1(x)[:, -1, :]
            logits = q1 @ E.T / TAU_LOSS
            probs = F.softmax(logits, dim=-1)
            top2 = probs.topk(2, dim=-1).values
            conf = top2[:, 0] / (top2[:, 1] + 1e-9)            # F1：相对比例置信度
            need = conf < CONF_RATIO
            n_round2 += int(need.sum().item())
            q2 = model.round2(x, q1)                            # F2：q1 直传，无重算
            q = torch.where(need.unsqueeze(-1), q2, q1)
            cos_d += float((1 - F.cosine_similarity(q, truth_vec, dim=-1)).sum())
            t5i, _ = topk_probs(q, E)
            t1 = t5i[:, 0]
            for r in range(chunk.size(0)):
                gt = spans[int(chunk[r] + SEQ)]
                pred_t = uniq_texts[int(t1[r])]
                lab = int(uid_arr[int(chunk[r] + SEQ)])       # -1=真值文本未见过
                top1_hit += int(pred_t == gt)
                top5_hit += int(any(uniq_texts[int(i)] == gt for i in t5i[r].tolist()))
                idx_hit += int(lab != -1 and int(t1[r]) == lab)
                pred_texts.append(pred_t); true_texts.append(gt)
                if len(examples) < 5:
                    pi, pv = topk_probs(q[r:r+1], E)
                    examples.append({"sample": int(chunk[r]), "truth": gt,
                                     "top5": [[int(pi[0][j]), uniq_texts[int(pi[0][j])],
                                               round(float(pv[0][j]), 4)] for j in range(5)]})
    pc, tc = Counter(pred_texts), Counter(true_texts)
    res = {
        "n": n, "top1_str_acc": round(top1_hit / n, 4),
        "top5_str_acc": round(top5_hit / n, 4), "top1_idx_acc": round(idx_hit / n, 4),
        "cos_dist": round(cos_d / n, 4),
        "round2_trig_rate": round(n_round2 / n, 4),
        "pred_freq_top10": [[t, round(c / n, 4)] for t, c in pc.most_common(10)],
        "true_freq_top10": [[t, round(c / n, 4)] for t, c in tc.most_common(10)],
        "top5_examples": examples,
    }
    print(f"[r3-eval {tag}] {json.dumps({k: res[k] for k in res if k not in ('pred_freq_top10','true_freq_top10','top5_examples')})} ({time.time()-t0:.0f}s)", flush=True)
    return res


# ---------- Req2.1 + F4：温度 Top-k 采样 rollout（重复惩罚） ----------
def rollout(model, E, uniq_texts, lat, starts, steps=20):
    """Top-k 采样生成；动态预算（相对置信度 <1.2 才二轮）；近 REP_WIN 步重复惩罚。"""
    gen = torch.Generator().manual_seed(11)
    reps, rounds2 = [], 0
    with torch.no_grad():
        for s0 in starts:
            ctx = lat[s0:s0 + SEQ].unsqueeze(0)
            gen_ids, recent = [], []
            for _ in range(steps):
                q1 = model.round1(ctx)[:, -1, :]               # (1,d)
                p1 = F.softmax(q1 @ E.T / TAU_LOSS, dim=-1)
                t2 = p1.topk(2, dim=-1).values[0]
                conf = float((t2[0] / (t2[1] + 1e-9)).item())  # F1 相对置信度
                q = q1
                if conf < CONF_RATIO:
                    q = model.round2(ctx, q1); rounds2 += 1   # F2 q1 直传
                scores = (q @ E.T / TAU_SAMPLE)[0]             # (V,)
                for j in recent:                               # F4 重复惩罚
                    scores[j] /= REP_PEN
                v, i = scores.topk(TOPK)
                pk = F.softmax(v, dim=-1)
                pick = int(i[int(torch.multinomial(pk, 1, generator=gen))])
                gen_ids.append(pick)
                recent = (recent + [pick])[-REP_WIN:]
                nxt = E[pick:pick + 1].unsqueeze(0)            # (1,1,d) 归一化库向量
                ctx = torch.cat([ctx[:, 1:, :], nxt], dim=1)
            reps.append(round(1.0 - len(set(gen_ids)) / len(gen_ids), 4))
    return {"repeat_rate": round(sum(reps) / len(reps), 4), "repeat_rates": reps,
            "round2_trigger_frac": round(rounds2 / (len(starts) * steps), 4),
            "conf_ratio": CONF_RATIO, "rep_pen": REP_PEN, "rep_win": REP_WIN}


def re_eval():
    """复评入口：加载已存 r3 ckpt，跑 Req2 监控 + Req3 动态预算 + rollout。"""
    t0 = time.time()
    torch.manual_seed(42)
    text = open(CORPUS, encoding="utf-8").read()
    tr_text, va_text, _, _ = doc_split(text)
    tr_spans = build_spans(tr_text); va_spans = build_spans(va_text)
    from l4_decode import RetrievalDecoder
    dec = RetrievalDecoder(CKPT, CORPUS, use_cache=False)
    tr_lat = encode_spans(dec, tr_spans); va_lat = encode_spans(dec, va_spans)
    E, uniq, uid_map = build_library(dec, tr_spans)
    uid_arr = torch.tensor([uid_map[s] for s in tr_spans])
    va_uid_arr = torch.tensor([uid_map.get(s, -1) for s in va_spans])
    model = RecurrentAR()
    model.load_state_dict(torch.load(OUT_CKPT, map_location="cpu",
                                     weights_only=False)["model_state"])
    model.eval()
    print(f"[re-eval] ready V={len(uniq)} EffRank={eff_rank(E):.1f} ({time.time()-t0:.0f}s)",
          flush=True)
    ev = evaluate(model, E, va_lat, va_spans, va_uid_arr, uniq, t0, tag="val")
    tr = evaluate(model, E, tr_lat[:20000], tr_spans[:20000], uid_arr[:20000],
                  uniq, t0, tag="train_head")
    starts = [8, 500, 2000, 5000, 9000, 13000, 16000, 19500]
    starts = [s for s in starts if s + SEQ < tr_lat.size(0)][:8]
    ro = rollout(model, E, uniq, tr_lat, starts)
    out = {"val": ev, "train_head": tr, "rollout": ro,
           "E_V": len(uniq), "E_eff_rank": round(eff_rank(E), 2),
           "conf_ratio": CONF_RATIO, "tau_sample": TAU_SAMPLE, "topk": TOPK,
           "idf_pow": IDF_POW, "rep_pen": REP_PEN, "rep_win": REP_WIN}
    json.dump(out, open(OUT_EVAL, "w"), ensure_ascii=False, indent=1)
    print("[re-eval] rollout:", json.dumps(ro), flush=True)
    print("[re-eval] saved", OUT_EVAL, flush=True)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "eval":
        re_eval()
    else:
        train()
