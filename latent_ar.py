# -*- coding: utf-8 -*-
"""
latent_ar.py — 隐空间自回归骨架（LATENT-AR v0.1 skeleton）
=========================================================
设计：LATENT_AR_DESIGN.md（2026-12-03）
核心：文本→span→冻结 target_encoder 的 latent 序列→因果 transformer 自回归
      预测下一 latent（cos 对齐主导）→span 库最近邻落回文本。

铁律（L4 尸检三条）：对齐主导 / decorr 只碰 encoder 侧 / 闸门=B−C 余量。
用法:
  python3 latent_ar.py smoke        # 冒烟：单批过拟合 + B−C 探针（预登记口径）
  python3 latent_ar.py train        # 全语料短训（后置）
"""
import os, sys, json, math, time
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(HERE, "input_augmented_fengxiao.txt")
CKPT = os.path.join(HERE, "checkpoints_spjepa_v511_archive/checkpoints_spjepa/fengxiao_best.pth")

SPAN_LEN = 2          # 固定 span 粒度（字符）
SEQ = 32              # latent 步窗口
D_MODEL = 128
LAYERS = 4
HEADS = 4
BATCH = 16
LR = 3e-4
L_VAR, L_DECORR = 0.5, 0.05   # 对齐主导：variance/decorr 只是保安

# ---------- 实例锁：防双开多写者日志竞态（2026-12-04 修） ----------
def _try_lock(tag):
    """tag 唯一（smoke/train 各一把锁）。已有活实例则拒绝启动，死锁残留则接管。"""
    lock_path = os.path.join(HERE, f"latent_ar_{tag}.lock")
    if os.path.exists(lock_path):
        try:
            pid = int(open(lock_path).read().strip())
            os.kill(pid, 0)  # 活性探测：活着抛不出异常
            print(f"[{tag}] 已有实例在跑 (pid {pid})，拒绝双开")
            return None
        except (ValueError, ProcessLookupError):
            print(f"[{tag}] 清理死锁残留锁")          # 进程已死，接管
        except PermissionError:
            print(f"[{tag}] 锁 pid {pid} 属他人进程，拒绝双开")
            return None
    with open(lock_path, "w") as f:
        f.write(str(os.getpid()))
    return lock_path

# ---------- 数据：文本 → latent 序列 ----------
def build_spans(text, span_len=SPAN_LEN):
    return [text[i:i+span_len] for i in range(0, len(text) - span_len, span_len)]

def encode_spans(decoder, spans, batch_size=512):
    """冻结 target_encoder 批量编码，返回 (N,128) 归一化 latents（no grad）"""
    out = []
    with torch.no_grad():
        for i in range(0, len(spans), batch_size):
            v = decoder._encode_batch(spans[i:i+batch_size])
            out.append(v)
            if (i // batch_size) % 10 == 0:
                print(f"  [encode] {min(i+batch_size,len(spans))}/{len(spans)}", flush=True)
    return torch.cat(out, 0)

# ---------- 模型：latent 上的因果 transformer ----------
class LatentAR(nn.Module):
    def __init__(self, d=D_MODEL, layers=LAYERS, heads=HEADS, seq=SEQ):
        super().__init__()
        self.in_proj = nn.Linear(d, d)
        self.pos = nn.Parameter(torch.randn(1, seq, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, d*4, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.tr = nn.TransformerEncoder(layer, layers)
        self.out_proj = nn.Linear(d, d)

    def forward(self, z_seq):
        """z_seq: (B, T, d) 已归一化 latents；返回 (B, T, d) 各位置的下一 latent 预测（归一化）"""
        T = z_seq.size(1)
        h = self.tr(self.in_proj(z_seq) + self.pos[:, :T, :],
                    mask=self._causal(T, z_seq.device))
        return F.normalize(self.out_proj(h), dim=-1)

    @staticmethod
    def _causal(T, dev):
        m = torch.triu(torch.ones(T, T, device=dev), diagonal=1).bool()
        return m  # nn.TransformerEncoder: True=禁止注意

# ---------- 损失：对齐主导 + 两道保安 ----------
def loss_fn(pred, target):
    """pred/target: (B,T,d) 归一化。L_align=cos 距离(主导)；var/decorr 池化 B×T 位置算，弱剂量"""
    l_align = 1.0 - (pred * target).sum(-1).mean()
    zp = pred.reshape(-1, pred.size(-1))
    zp = zp - zp.mean(0, keepdim=True)             # 去均值防均值坍缩骗过 variance
    l_var = F.relu(1.0 - zp.var(0, unbiased=False).sqrt().mean())  # 方差保安（池化，B=1 亦稳健）
    cov = (zp.T @ zp) / zp.size(0)
    l_decorr = (cov - torch.eye(cov.size(-1), device=cov.device)
                * cov.diagonal()).pow(2).mean()
    return l_align + L_VAR*l_var + L_DECORR*l_decorr, {
        "align": round(float(l_align.item()), 4),
        "var": round(float(l_var.item()), 4),
        "decorr": round(float(l_decorr.item()), 4)}

# ---------- 冒烟 ----------
def smoke():
    lock = _try_lock("smoke")
    if lock is None:
        return 1
    try:
        return _smoke_body()
    finally:
        os.remove(lock)

def _smoke_body():
    t0 = time.time()
    text = open(CORPUS, encoding="utf-8").read()
    spans = build_spans(text)
    print(f"[smoke] spans={len(spans)} (粒度 {SPAN_LEN} 字符)")
    from l4_decode import RetrievalDecoder
    dec = RetrievalDecoder(CKPT, CORPUS, use_cache=False)
    latents = encode_spans(dec, spans[:20000])
    print(f"[smoke] latents {tuple(latents.shape)}  {time.time()-t0:.0f}s")

    # 单批过拟合：取 1 个窗口反复训练（预登记：cos≥0.9 绿）
    model = LatentAR()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
    z_win = latents[:SEQ+1].unsqueeze(0)           # (1, SEQ+1, d)
    x_seq, y_seq = z_win[:, :-1, :], z_win[:, 1:, :]
    print("[smoke] 单批过拟合 300 步 ...")
    for step in range(300):
        pred = model(x_seq)
        loss, parts = loss_fn(pred, y_seq)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 50 == 0 or step == 299:
            print(f"  step {step:3d} align={parts['align']:.4f} "
                  f"var={parts['var']:.4f} decorr={parts['decorr']:.4f}", flush=True)

    # B−C 探针（预登记闸门）：训练窗口内 pred→真值 vs pred→随机 span
    with torch.no_grad():
        pred = model(x_seq)[:, -1, :]
        y_true = y_seq[:, -1, :]
        b = float((pred * y_true).sum(-1).mean().item())
        rnd = F.normalize(latents[torch.randint(0, latents.size(0), (200,),
                                 generator=torch.Generator().manual_seed(3))], dim=-1)
        c = float((pred @ rnd.T).mean().item())
    verdict = "GREEN" if (b >= 0.9 and b - c >= 0.5) else (
        "YELLOW" if b > c else "RED")
    out = {"align_final": parts["align"], "B_pred_vs_true": round(b, 4),
           "C_pred_vs_random": round(c, 4), "margin": round(b - c, 4),
           "verdict": verdict, "elapsed_s": round(time.time() - t0, 1)}
    print("[smoke]", json.dumps(out, ensure_ascii=False))
    json.dump(out, open(os.path.join(HERE, "latent_ar_smoke.json"), "w"),
              ensure_ascii=False, indent=1)
    print("[SAVED] latent_ar_smoke.json")
    return 0 if verdict != "RED" else 1

def train():
    """全语料短训 + 三把尺子（预登记 2026-12-03 深夜）：
    尺1 B−C 余量（留出段）｜尺2 漂移曲线（20 步 sim 衰减）｜尺3 重复 span 率（TA 对赌 >50%）"""
    lock = _try_lock("train")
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
    spans = build_spans(text)
    n_hold = int(len(spans) * 0.10)
    train_spans, hold_spans = spans[:-n_hold], spans[-n_hold:]
    print(f"[train] spans={len(spans)} train={len(train_spans)} holdout={n_hold}", flush=True)

    from l4_decode import RetrievalDecoder
    dec = RetrievalDecoder(CKPT, CORPUS, use_cache=False)
    tr_lat = encode_spans(dec, train_spans)
    ho_lat = encode_spans(dec, hold_spans)
    print(f"[train] latents tr={tuple(tr_lat.shape)} ho={tuple(ho_lat.shape)} "
          f"{time.time()-t0:.0f}s", flush=True)

    model = LatentAR()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.1)
    N = tr_lat.size(0)
    rng = torch.Generator().manual_seed(9)
    STEPS = 2000
    for step in range(1, STEPS + 1):
        idx = torch.randint(0, N - SEQ - 1, (BATCH,), generator=rng)
        z = tr_lat[idx.unsqueeze(1) + torch.arange(SEQ + 1)]     # (B, SEQ+1, d)
        x_seq, y_seq = z[:, :-1, :], z[:, 1:, :]
        pred = model(x_seq)
        loss, parts = loss_fn(pred, y_seq)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 200 == 0:
            print(f"  step {step:4d} align={parts['align']:.4f} var={parts['var']:.4f} "
                  f"decorr={parts['decorr']:.4f} {time.time()-t0:.0f}s", flush=True)

    # ── 尺1：留出段 B−C 余量 ──
    with torch.no_grad():
        idx = torch.randint(0, ho_lat.size(0) - SEQ - 1, (32,), generator=rng)
        z = ho_lat[idx.unsqueeze(1) + torch.arange(SEQ + 1)]
        pred = model(z[:, :-1, :])
        b = float((pred * z[:, 1:, :]).sum(-1).mean().item())
        rnd = F.normalize(tr_lat[torch.randint(0, tr_lat.size(0), (500,), generator=rng)], dim=-1)
        c = float((pred.reshape(-1, D_MODEL) @ rnd.T).mean().item())

    # ── 尺2/3：生成 20 步 × 8 个 prompt，漂移曲线 + 重复率 ──
    starts = [8, 500, 2000, 5000, 9000, 13000, 16000, 19500]
    drift, rep_rates = [], []
    with torch.no_grad():
        for s0 in starts:
            ctx = tr_lat[s0:s0+SEQ].unsqueeze(0)
            gen, sims = [], []
            for _ in range(20):
                p = model(ctx)[:, -1, :]
                sims_ = (p @ F.normalize(tr_lat, dim=-1).T).squeeze(0)
                top = int(sims_.argmax().item())
                sims.append(round(float(sims_.max().item()), 4))
                gen.append(top)
                nxt = F.normalize(tr_lat[top:top+1], dim=-1).unsqueeze(1)  # (1,1,d)
                ctx = torch.cat([ctx[:, 1:, :], nxt], dim=1)
            drift.append(sims)
            rep_rates.append(round(1.0 - len(set(gen)) / len(gen), 4))
    avg_drift = [round(sum(d[i] for d in drift) / len(drift), 4) for i in range(20)]
    rep_rate = round(sum(rep_rates) / len(rep_rates), 4)

    out = {"holdout_B": round(b, 4), "holdout_C": round(c, 4),
           "margin": round(b - c, 4), "drift_curve_step1_20": avg_drift,
           "drift_step1": avg_drift[0], "drift_step20": avg_drift[-1],
           "repeat_rate": rep_rate, "repeat_rates_8prompts": rep_rates,
           "bet_TA": "repeat_rate > 0.5 (TA 盲猜差)", "bet_SU": "repeat_rate <= 0.5",
           "steps": STEPS, "elapsed_s": round(time.time() - t0, 1)}
    print("[train]", json.dumps({k: v for k, v in out.items() if k != "drift_curve_step1_20"},
                                ensure_ascii=False), flush=True)
    print("  drift:", avg_drift, flush=True)
    json.dump(out, open(os.path.join(HERE, "latent_ar_train.json"), "w"),
              ensure_ascii=False, indent=1)
    torch.save({"model_state": model.state_dict()}, os.path.join(HERE, "latent_ar_ckpt.pth"))
    print("[SAVED] latent_ar_train.json + latent_ar_ckpt.pth", flush=True)

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    sys.exit(smoke() if cmd == "smoke" else train())
