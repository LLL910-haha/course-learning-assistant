# -*- coding: utf-8 -*-
"""根据 summary.json 生成结果图（图3）与分组对照图。"""
import json
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app import config

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

OUT = config.EVAL_RESULT_DIR
LABELS = {"A_norag": "A 无RAG", "B_vector": "B 纯向量", "C_hybrid": "C 混合(完整)"}
COLORS = ["#8FA8C8", "#4A7FC1", "#1E4FA8"]


def main():
    with open(os.path.join(OUT, "summary.json"), encoding="utf-8") as f:
        s = json.load(f)
    keys = [k for k in ["A_norag", "B_vector", "C_hybrid"] if k in s]
    x = np.arange(len(keys))
    w = 0.22

    # 图3：核心质量与效率指标分组柱状图
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    metrics1 = ["检索命中率", "任务完成率", "忠实引用率", "幻觉率"]
    for i, m in enumerate(metrics1):
        vals = [s[k][m] for k in keys]
        axes[0].bar(x + (i - 1.5) * w, vals, w, label=m)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([LABELS[k] for k in keys])
    axes[0].set_ylim(0, 1.08)
    axes[0].set_ylabel("比例")
    axes[0].set_title("质量指标对比")
    axes[0].legend(fontsize=8, ncol=2)
    axes[0].grid(axis="y", alpha=0.3)

    metrics2 = ["正常完成率", "边界完成率", "失败拦截率"]
    for i, m in enumerate(metrics2):
        vals = [s[k][m] for k in keys]
        axes[1].bar(x + (i - 1) * w, vals, w, label=m)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([LABELS[k] for k in keys])
    axes[1].set_ylim(0, 1.08)
    axes[1].set_ylabel("比例")
    axes[1].set_title("分层任务完成率")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    p1 = os.path.join(OUT, "fig3_metrics.png")
    plt.savefig(p1, dpi=160)
    plt.close()

    # 效率对比图
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    lat = [s[k]["平均响应秒"] for k in keys]
    tok = [s[k]["平均token"] for k in keys]
    b1 = ax.bar(x - w / 2, lat, w, label="平均响应时长(s)")
    ax2 = ax.twinx()
    b2 = ax2.bar(x + w / 2, tok, w, label="平均token", color="#C98A3A")
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[k] for k in keys])
    ax.set_ylabel("平均响应时长 (s)")
    ax2.set_ylabel("平均 token")
    ax.set_title("效率代价对比")
    ax.grid(axis="y", alpha=0.3)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")
    plt.tight_layout()
    p2 = os.path.join(OUT, "fig4_efficiency.png")
    plt.savefig(p2, dpi=160)
    plt.close()
    print("saved:", p1, p2)


if __name__ == "__main__":
    main()
