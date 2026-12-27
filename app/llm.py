# -*- coding: utf-8 -*-
"""Ollama 本地模型接口封装：生成与向量化。"""
import json
import numpy as np
import requests
from . import config


def chat(messages, think=False, options=None):
    """调用 Ollama 原生 /api/chat；think=false 避免推理 token 耗尽导致空答复。"""
    payload = {
        "model": config.GEN_MODEL,
        "messages": messages,
        "stream": False,
        "think": think,
        "options": options or config.GEN_OPTIONS,
    }
    resp = requests.post(
        f"{config.OLLAMA_HOST}/api/chat",
        json=payload,
        timeout=config.REQUEST_TIMEOUT,
    )
    resp.raise_for_status()
    data = resp.json()
    msg = data.get("message", {})
    return {
        "content": (msg.get("content") or "").strip(),
        "prompt_eval_count": data.get("prompt_eval_count", 0),
        "eval_count": data.get("eval_count", 0),
        "total_duration": data.get("total_duration", 0),
    }


def embed(texts):
    """调用 Ollama /api/embed 获取向量，返回 shape=(n, dim) 的 ndarray。"""
    if isinstance(texts, str):
        texts = [texts]
    payload = {"model": config.EMBED_MODEL, "input": texts}
    resp = requests.post(
        f"{config.OLLAMA_HOST}/api/embed",
        json=payload,
        timeout=config.REQUEST_TIMEOUT,
    )
    resp.raise_for_status()
    data = resp.json()
    vectors = data.get("embeddings") or []
    if not vectors:
        raise RuntimeError(f"embedding 返回为空，请确认模型 {config.EMBED_MODEL} 已拉取")
    return np.asarray(vectors, dtype=np.float32)


def cosine_sim(a, b):
    """矩阵 a(n,d) 与向量 b(d,) 或矩阵 b(m,d) 的余弦相似度。"""
    a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)
    if b.ndim == 1:
        b_norm = b / (np.linalg.norm(b) + 1e-8)
        return a_norm @ b_norm
    b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-8)
    return a_norm @ b_norm.T
