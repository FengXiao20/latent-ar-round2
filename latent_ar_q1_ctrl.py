# -*- coding: utf-8 -*-
"""latent_ar_q1_ctrl.py —— 2000 步纯 q1 对照实验（2026-12-07 TA 拍板"跑！"）

问题：双轮修订（q2）在 128 维小模型上是否伪需求？
设计：与 r3 完全同预算（2000 步/batch16/seed 42+9/文档切分/E 库/CE 无权重），
     唯一变量 = 砍掉 round2（训练无二轮监督，推理无动态预算）。
预登记判决线（对 r3：val 15.1%/top5 21.5%/cos 0.7145/触发率 93-100%）：
  ctrl ≈ 15.1%（±0.5）→ round2 在此预算零贡献，伪需求实锤
  ctrl 明显 < 15.1%     → round2 的监督在塑形共享核心，有隐性价值
  ctrl 明显 > 15.1%     → round2 在干扰梯度，负资产
配套证据：r3.2（8000 步）触发率仍 57.2%——动态预算从未省到算力。
"""
import json, os, time
import torch
import torch.nn.functional as F
from latent_ar import (LatentAR, build_spans, encode_spans, CORPUS, CKPT,
                       SEQ, D_MODEL, _try_lock)
from latent_ar_r3 import (doc_split, build_library, ce_loss, eff_rank,
                           TAU_LOSS, TAU_SAMPLE, TOPK, REP_PEN, REP_WIN,
                           BATCH, LR)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_CKPT = os.path.join(HERE, "latent_ar_q1_ckpt.pth")
OUT_JSON = os.path.join(HERE, "latent_ar_q1_eval.json")
STEPS = 2000


def evaluate_q1(model, E, lat, spans, uniq_texts, t0, tag="val", n=1000):
    """纯 q1 teacher-forced 评估（无 round2，触发率恒 0）。"""
    from collections import Counter
    B = 128
    gen = torch.Generator().manual_seed(7)
    order = torch.randperm(lat.size(0) - SEQ - 1, generator=gen)[:n]
    top1_hit = top5_hit = 0
    cos_d = 0.0
    pred_texts, true_texts = [], []
    with torch.no_grad():
        for lo in range(0, n, B):
            chunk = order[lo:lo + B]
            x = lat[chunk.unsqueeze(1) + torch.arange(SEQ)]
            truth_vec = lat[chunk + SEQ]
            q = model(x)[:, -1, :]
            cos_d += float((1 - F.cosine_similarity(q, truth_vec, dim=-1)).sum())
            logits = q @ E.T / TAU_SAMPLE
            t5i = logits.topk(5, dim=-1).indices
            t1 = t5i[:, 0]
            for r in range(chunk.size(0)):
                gt = spans[int(chunk[r] + SEQ)]
                pred_t = uniq_texts[int(t1[r])]
                top1_hit += int(pred_t == gt)
                top5_hit += int(any(uniq_texts[int(i)] == gt for i in t5i[r].tolist()))
                pred_texts.append(pred_t); true_texts.append(gt)
    pc, tc = Counter(pred_texts), Counter(true_texts)
    res = {"n": n, "top1_str_acc": round(top1_hit / n, 4),
           "top5_str_acc": round(top5_hit / n, 4),
           "cos_dist": round(cos_d / n, 4),
           "round2_trig_rate": 0.0,
           "pred_freq_top10": [[t, round(c / n, 4)] for t, c in pc.most_common(10)],
           "true_freq_top10": [[t, round(c / n, 4)] for t, c in tc.most_common(10)]}
    print(f"[q1-eval {tag}] {json.dumps({k: res[k] for k in res if k not in ('pred_freq_top10','true_freq_top10')})} ({time.time()-t0:.0f}s)", flush=True)
    return res


def rollout_q1(model, E, lat, starts, rep_pen, steps=20):
    """纯 q1 rollout；rep_pen=1.0 即无 F4 惩罚（对 r3 口径），2.0 对 F4 口径。"""
    gen = torch.Generator().manual_seed(11)
    reps = []
    with torch.no_grad():
        for s0 in starts:
            ctx = lat[s0:s0 + SEQ].unsqueeze(0)
            gen_ids, recent = [], []
            for _ in range(steps):
                q = model(ctx)[:, -1, :]
                scores = (q @ E.T / TAU_SAMPLE)[0]
                for j in recent:
                    scores[j] /= rep_pen
                v, i = scores.topk(TOPK)
                pk = F.softmax(v, dim=-1)
                pick = int(i[int(torch.multinomial(pk, 1, generator=gen))])
                gen_ids.append(pick)
                recent = (recent + [pick])[-REP_WIN:]
                nxt = E[pick:pick + 1].unsqueeze(0)
                ctx = torch.cat([ctx[:, 1:, :], nxt], dim=1)
            reps.append(round(1.0 - len(set(gen_ids)) / len(gen_ids), 4))
    return round(sum(reps) / len(reps), 4)


def main():
    lock = _try_lock("train_q1")
    if lock is None:
        return
    try:
        _main_body()
    finally:
        os.remove(lock)


def _main_body():
    t0 = time.time()
    torch.manual_seed(42)
    text = open(CORPUS, encoding="utf-8").read()
    tr_text, va_text, _, _ = doc_split(text)
    tr_spans = build_spans(tr_text); va_spans = build_spans(va_text)
    print(f"[q1] spans tr={len(tr_spans)} va={len(va_spans)}", flush=True)
    from l4_decode import RetrievalDecoder
    dec = RetrievalDecoder(CKPT, CORPUS, use_cache=False)
    tr_lat = encode_spans(dec, tr_spans); va_lat = encode_spans(dec, va_spans)
    E, uniq, uid_map = build_library(dec, tr_spans)
    uid_arr = torch.tensor([uid_map[s] for s in tr_spans])
    print(f"[q1] E V={len(uniq)} EffRank={eff_rank(E):.1f} ({time.time()-t0:.0f}s)", flush=True)

    model = LatentAR()                       # 纯 q1：无 RecurrentAR 包装
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.1)
    N = tr_lat.size(0)
    rng = torch.Generator().manual_seed(9)
    for step in range(1, STEPS + 1):
        idx = torch.randint(0, N - SEQ - 1, (BATCH,), generator=rng)
        z = tr_lat[idx.unsqueeze(1) + torch.arange(SEQ + 1)]
        x_seq = z[:, :-1, :]
        y_lab = uid_arr[idx.unsqueeze(1) + torch.arange(1, SEQ + 1)]
        q1 = model(x_seq)
        loss = ce_loss(q1.reshape(-1, D_MODEL), E, y_lab.reshape(-1))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 200 == 0:
            print(f"  step {step:4d} CE={float(loss):.4f} {time.time()-t0:.0f}s", flush=True)

    torch.save({"model_state": model.state_dict(),
                "meta": {"steps": STEPS, "pure_q1": True, "V_E": len(uniq)}}, OUT_CKPT)

    ev = evaluate_q1(model, E, va_lat, va_spans, uniq, t0, tag="val")
    tr = evaluate_q1(model, E, tr_lat[:20000], tr_spans[:20000], uniq, t0, tag="train_head")
    starts = [s for s in [8, 500, 2000, 5000, 9000, 13000, 16000, 19500]
               if s + SEQ < tr_lat.size(0)][:8]
    ro_norep = rollout_q1(model, E, tr_lat, starts, rep_pen=1.0)
    ro_rep = rollout_q1(model, E, tr_lat, starts, rep_pen=REP_PEN)
    out = {"val": ev, "train_head": tr,
           "rollout_noF4": {"repeat_rate": ro_norep},
           "rollout_F4": {"repeat_rate": ro_rep, "rep_pen": REP_PEN},
           "E_V": len(uniq), "steps": STEPS,
           "elapsed_s": round(time.time() - t0, 1)}
    json.dump(out, open(OUT_JSON, "w"), ensure_ascii=False, indent=1)
    print(f"[q1] rollout noF4={ro_norep} F4={ro_rep}", flush=True)
    print("[q1] saved", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
