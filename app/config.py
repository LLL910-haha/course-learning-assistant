# -*- coding: utf-8 -*-
"""全局配置。所有路径基于项目根目录，保证他人按 README 可复跑。"""
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
CORPUS_PATH = os.path.join(DATA_DIR, "corpus.json")
EVAL_SET_PATH = os.path.join(DATA_DIR, "eval_set.jsonl")
EVAL_RESULT_DIR = os.path.join(BASE_DIR, "eval_results")

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
GEN_MODEL = os.environ.get("GEN_MODEL", "qwen3.5:latest")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")
# 离线环境无法下载外部 embedding 模型时，使用本地 TF-IDF 向量通道（可复跑）
USE_OLLAMA_EMBED = os.environ.get("USE_OLLAMA_EMBED", "0") == "1"

GEN_OPTIONS = {
    "temperature": 0,
    "num_predict": 512,
    "num_ctx": 4096,
}
TOP_K = 4
MAX_STEPS = 6
MAX_HISTORY_TURNS = 6
REQUEST_TIMEOUT = 120
