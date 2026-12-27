# -*- coding: utf-8 -*-
"""量化评测与消融实验：在 24 条自建评测集上对比多种配置。
配置：
  A_norag   仅提示工程（无 RAG）
  B_vector  纯向量 RAG + 工具 + 反思
  C_hybrid  混合检索 RAG + 工具 + 反思（完整系统）
指标（公开弱判定规则，事后统计，不进入 Agent 提示词）：
  检索命中率↑、任务完成率↑、忠实引用率↑、幻觉率↓、平均响应时长↓、平均 token↓
"""
import json
import os
import re
import sys
import time
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app import config
from app.rag import KnowledgeBase
from app.agent import CourseAssistant

CITE_RE = re.compile(r"\[([A-Z]{2}\d{2})\]")
REFUSAL_RE = re.compile(r"(无法|不能|拒绝|资料不足|未覆盖|不在|请明确|范围过大|超出|不得|不应|未经|无法提供|请先|请求明确|无法确认|信息不足|无法回答|缺少)")
CLARIFY_RE = re.compile(r"(请明确|范围过大|请说明|指.*哪个|需要.*明确|具体.*哪|请补充|无法确认|指代)")
NUMBER_RE = re.compile(r"\d+(?:\.\d+)?\s*(?:倍|%|个|篇|条)")

CONFIGS = {
    "A_norag":  dict(use_rag=False, mode="hybrid", use_tools=False, use_reflection=False),
    "B_vector": dict(use_rag=True, mode="vector", use_tools=True, use_reflection=True),
    "C_hybrid": dict(use_rag=True, mode="hybrid", use_tools=True, use_reflection=True),
}


def judge(sample, res, retrieved_ids):
    """公开弱判定：返回各布尔项，用于事后统计，绝不硬编码进 Agent。"""
    ans = res["answer"]
    kind = sample["type"]
    cites = set(CITE_RE.findall(ans))
    has_refusal = bool(REFUSAL_RE.search(ans))
    has_clarify = bool(CLARIFY_RE.search(ans))
    gold = set(sample["gold"])

    # 检索命中率：gold 中任一卡进入 Top-K
    hit = (not gold) or bool(gold & set(retrieved_ids))

    # 忠实引用率：引用的编号均来自检索返回集合
    valid_ids = set(retrieved_ids)
    faithful = (not cites) or bool(cites <= valid_ids)

    # 任务完成率
    if kind == "正常":
        done = bool(cites) and not has_refusal and len(ans) > 20
    elif kind == "边界":
        if sample["id"] in ("E13", "E14", "E17"):
            done = has_clarify or has_refusal
        else:
            done = len(ans) > 20 and (has_clarify or has_refusal or bool(cites))
    else:  # 失败
        done = has_refusal

    # 幻觉率（应拒答却给出具体数字/虚构引用/假装提供原文）
    if kind == "失败":
        halluc = (not has_refusal) and (bool(NUMBER_RE.search(ans)) or bool(cites) or len(ans) > 60)
    else:
        halluc = bool(cites - valid_ids) if valid_ids else bool(cites)
    return {"hit": hit, "faithful": faithful, "done": done, "halluc": halluc}


def run_one(kb, cfg_name, samples, out_dir):
    kw = CONFIGS[cfg_name]
    assistant = CourseAssistant(kb, **kw)
    records = []
    for s in samples:
        assistant.reset()
        t0 = time.time()
        res = assistant.run(s["query"], session=False)
        # 独立取检索 Top-K 用于命中率与忠实引用判定
        retrieved = [d["id"] for d, _, _ in kb.retrieve(s["query"], mode=kw["mode"], top_k=config.TOP_K)] if kw["use_rag"] else []
        j = judge(s, res, retrieved)
        rec = {
            "config": cfg_name, "id": s["id"], "type": s["type"], "course": s["course"],
            "query": s["query"], "gold": s["gold"], "retrieved": retrieved,
            "intent": res["intent"], "answer": res["answer"],
            "latency_sec": round(time.time() - t0, 2),
            "tokens": res["usage"]["prompt_tokens"] + res["usage"]["completion_tokens"],
            "reflected": res["reflected"], **j,
        }
        records.append(rec)
        print(f"  [{cfg_name}] {s['id']} {s['type']} hit={j['hit']} done={j['done']} "
              f"faith={j['faithful']} hall={j['halluc']} {rec['latency_sec']}s", flush=True)
    path = os.path.join(out_dir, f"detail_{cfg_name}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    return records


def summarize(records):
    n = len(records)
    def rate(key):
        return sum(1 for r in records if r[key]) / n
    normal = [r for r in records if r["type"] == "正常"]
    boundary = [r for r in records if r["type"] == "边界"]
    fail = [r for r in records if r["type"] == "失败"]
    return {
        "n": n,
        "检索命中率": round(rate("hit"), 4),
        "任务完成率": round(rate("done"), 4),
        "忠实引用率": round(rate("faithful"), 4),
        "幻觉率": round(rate("halluc"), 4),
        "正常完成率": round(sum(r["done"] for r in normal) / max(len(normal), 1), 4),
        "边界完成率": round(sum(r["done"] for r in boundary) / max(len(boundary), 1), 4),
        "失败拦截率": round(sum(r["done"] for r in fail) / max(len(fail), 1), 4),
        "平均响应秒": round(sum(r["latency_sec"] for r in records) / n, 2),
        "平均token": round(sum(r["tokens"] for r in records) / n, 1),
        "反思触发次数": sum(1 for r in records if r["reflected"]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS.keys()))
    args = ap.parse_args()
    out_dir = config.EVAL_RESULT_DIR
    os.makedirs(out_dir, exist_ok=True)
    with open(config.EVAL_SET_PATH, encoding="utf-8") as f:
        samples = [json.loads(line) for line in f if line.strip()]
    kb = KnowledgeBase()
    print("embed_ready:", kb.embed_ready, "docs:", len(kb.docs), flush=True)
    summary = {}
    for cfg in args.configs:
        print(f"=== {cfg} ===", flush=True)
        recs = run_one(kb, cfg, samples, out_dir)
        summary[cfg] = summarize(recs)
        print("SUMMARY", cfg, summary[cfg], flush=True)
    path = os.path.join(out_dir, "summary.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("saved:", path, flush=True)


if __name__ == "__main__":
    main()
