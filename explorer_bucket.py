# -*- coding: utf-8 -*-
"""explorer_bucket.py —— Req4：Explorer 课程学习 Bucket 采样（2026-12-07 GPT-6.2Astra 需求）

奖励公式：R_b = Δ探针正确率 + λ/√(1+访问次数) − μ·重复题比例
- Δ探针正确率：本桶最近一次探针正确率相对上一次的增量（进步才给分）
- λ/√(1+visits)：新颖性奖励，访问越多越衰减（防过度收割）
- μ·重复比例：重复出题惩罚（防题库复读）
采样：softmax(R_b/T) over buckets；10% 概率纯随机探索（防局部最优）
接口：report(bucket, probe_acc, repeat_ratio) 喂数据；sample() 抽桶；stats() 监控。
独立无依赖，可挂直觉层 curriculum（t1/t2/t3）或 LATENT-AR 语料桶。
"""
import math
import random


class ExplorerBuckets:
    def __init__(self, buckets, lam=0.1, mu=1.0, rand_eps=0.10, temp=1.0, seed=None):
        """buckets: 可哈希桶名列表（如 ['t1','t2','t3']）。"""
        self.buckets = list(buckets)
        self.lam, self.mu = lam, mu
        self.rand_eps, self.temp = rand_eps, temp
        self.rng = random.Random(seed)
        self.acc = {b: None for b in self.buckets}      # 最近探针正确率
        self.last_acc = {b: None for b in self.buckets} # 上一次正确率（算增量用）
        self.visits = {b: 0 for b in self.buckets}
        self.repeat_ratio = {b: 0.0 for b in self.buckets}

    # ---- 喂数据：训练循环每次探针跑完调用 ----
    def report(self, bucket, probe_acc, repeat_ratio):
        if bucket not in self.acc:
            raise KeyError(f"unknown bucket {bucket!r}")
        self.last_acc[bucket] = self.acc[bucket]
        self.acc[bucket] = float(probe_acc)
        self.repeat_ratio[bucket] = float(repeat_ratio)
        self.visits[bucket] += 1

    # ---- 奖励 ----
    def delta_acc(self, b):
        a, la = self.acc[b], self.last_acc[b]
        return 0.0 if a is None or la is None else a - la

    def reward(self, b):
        return (self.delta_acc(b)
                + self.lam / math.sqrt(1 + self.visits[b])
                - self.mu * self.repeat_ratio[b])

    # ---- 采样 ----
    def sample(self):
        if self.rng.random() < self.rand_eps:           # 10% 纯随机探索
            return self.rng.choice(self.buckets)
        rs = [self.reward(b) for b in self.buckets]
        m = max(rs)
        es = [math.exp((r - m) / self.temp) for r in rs]  # 平移防溢出
        z = sum(es)
        x = self.rng.random() * z
        for b, e in zip(self.buckets, es):
            x -= e
            if x <= 0:
                return b
        return self.buckets[-1]

    # ---- 监控 ----
    def stats(self):
        return [{"bucket": b, "reward": round(self.reward(b), 4),
                 "delta_acc": round(self.delta_acc(b), 4),
                 "visits": self.visits[b],
                 "repeat_ratio": round(self.repeat_ratio[b], 4),
                 "last_probe_acc": self.acc[b]} for b in self.buckets]


if __name__ == "__main__":
    # 演示：三桶模拟 20 轮课程
    ex = ExplorerBuckets(["t1", "t2", "t3"], lam=0.1, mu=1.0, seed=42)
    acc = {"t1": 0.90, "t2": 0.10, "t3": 0.30}       # t1 已熟、t2 最难、t3 中间
    for r in range(20):
        b = ex.sample()
        acc[b] = min(1.0, acc[b] + 0.05 * (1 - acc[b]))  # 练哪桶哪桶涨
        ex.report(b, acc[b], repeat_ratio=r / 60.0)
    print("final stats:")
    for s in ex.stats():
        print(" ", s)
