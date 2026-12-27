# -*- coding: utf-8 -*-
"""RAG 检索层：BM25 关键词检索 + 向量语义检索 + RRF 融合 + 可选重排序。
支持三种模式用于消融：vector（纯向量）、bm25（纯关键词）、hybrid（混合）。
"""
import json
import math
import re
from collections import Counter
import numpy as np
from . import config, llm


def tokenize(text):
    """中英混合分词：英文/数字按词，中文按字与二字组合，兼顾专有名词与语义。"""
    text = text.lower()
    en = re.findall(r"[a-z0-9]+(?:[.+\-][a-z0-9]+)*", text)
    zh = re.findall(r"[\u4e00-\u9fff]+", text)
    toks = list(en)
    for seg in zh:
        toks.extend(list(seg))
        for i in range(len(seg) - 1):
            toks.append(seg[i:i + 2])
    return toks


class BM25:
    def __init__(self, docs_tokens, k1=1.5, b=0.75):
        self.docs_tokens = docs_tokens
        self.k1, self.b = k1, b
        self.n = len(docs_tokens)
        self.lens = [len(d) for d in docs_tokens]
        self.avgdl = sum(self.lens) / max(self.n, 1)
        self.df = Counter()
        for d in docs_tokens:
            for t in set(d):
                self.df[t] += 1
        self.idf = {
            t: math.log(1 + (self.n - df + 0.5) / (df + 0.5))
            for t, df in self.df.items()
        }

    def search(self, query, top_k=10):
        q = tokenize(query)
        scores = []
        for i, d in enumerate(self.docs_tokens):
            tf = Counter(d)
            dl = self.lens[i]
            s = 0.0
            for t in q:
                if t not in tf:
                    continue
                f = tf[t]
                denom = f + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                s += self.idf.get(t, 0.0) * (f * (self.k1 + 1)) / denom
            scores.append((i, s))
        scores.sort(key=lambda x: -x[1])
        return [(i, s) for i, s in scores[:top_k] if s > 0]


class KnowledgeBase:
    def __init__(self, corpus_path=None):
        path = corpus_path or config.CORPUS_PATH
        with open(path, encoding="utf-8") as f:
            self.docs = json.load(f)
        self.texts = [
            f"{d['course']} {d['title']} {' '.join(d['keywords'])} {d['content']}"
            for d in self.docs
        ]
        self.tokens = [tokenize(t) for t in self.texts]
        self.bm25 = BM25(self.tokens)
        self._vectors = None
        self._embed_ready = False

    def build_vectors(self):
        """批量计算向量并缓存。默认使用本地 TF-IDF 向量（离线可复跑），
        设置 USE_OLLAMA_EMBED=1 且已拉取 EMBED_MODEL 时改用神经向量，失败自动降级。"""
        if config.USE_OLLAMA_EMBED:
            try:
                self._vectors = llm.embed(self.texts)
                self._embed_ready = True
                return self._vectors
            except Exception:
                pass
        self._vectors = self._tfidf_vectors()
        self._embed_ready = False
        return self._vectors

    def _tfidf_vectors(self):
        df = Counter()
        for toks in self.tokens:
            for t in set(toks):
                df[t] += 1
        idf = {t: math.log((len(self.tokens) + 1) / (c + 1)) + 1 for t, c in df.items()}
        vocab = {t: i for i, t in enumerate(idf)}
        mat = np.zeros((len(self.tokens), len(vocab)), dtype=np.float32)
        for i, toks in enumerate(self.tokens):
            for t, c in Counter(toks).items():
                if t in vocab:
                    mat[i, vocab[t]] = (1 + math.log(c)) * idf[t]
        return mat

    @property
    def embed_ready(self):
        if self._vectors is None:
            self.build_vectors()
        return self._embed_ready

    def _vector_search(self, query, top_k=10):
        if self._vectors is None:
            self.build_vectors()
        if self._embed_ready:
            try:
                qv = llm.embed(query)
                if qv.shape[-1] == self._vectors.shape[1]:
                    sims = llm.cosine_sim(self._vectors, qv)
                    order = np.argsort(-sims)[:top_k]
                    return [(int(i), float(sims[i])) for i in order if sims[i] > 0]
            except Exception:
                pass
        # 本地 TF-IDF 查询向量（与 build_vectors 的词表一致）
        df = Counter()
        for toks in self.tokens:
            for t in set(toks):
                df[t] += 1
        idf = {t: math.log((len(self.tokens) + 1) / (c + 1)) + 1 for t, c in df.items()}
        vocab = {t: i for i, t in enumerate(idf)}
        qt = tokenize(query)
        qv2 = np.zeros(len(vocab), dtype=np.float32)
        for t, c in Counter(qt).items():
            if t in vocab:
                qv2[vocab[t]] = (1 + math.log(c)) * idf[t]
        sims = llm.cosine_sim(self._vectors, qv2)
        order = np.argsort(-sims)[:top_k]
        return [(int(i), float(sims[i])) for i in order if sims[i] > 0]

    @staticmethod
    def rrf(rank_lists, k=60):
        """倒数排名融合，合并多路检索结果。"""
        fused = {}
        for rl in rank_lists:
            for rank, (idx, _) in enumerate(rl, start=1):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank)
        return sorted(fused.items(), key=lambda x: -x[1])

    def retrieve(self, query, mode="hybrid", top_k=config.TOP_K):
        """返回 [(doc, score, sourcestr)]，sourcestr 标明命中的检索通道。"""
        pool = max(top_k * 3, 12)
        bm = self.bm25.search(query, top_k=pool)
        vec = self._vector_search(query, top_k=pool)
        if mode == "bm25":
            ranked = bm
            tag = {i: "bm25" for i, _ in bm}
        elif mode == "vector":
            ranked = vec
            tag = {i: "vector" for i, _ in vec}
        else:
            ranked = self.rrf([bm, vec])
            bset = {i for i, _ in bm}
            vset = {i for i, _ in vec}
            tag = {
                i: ("both" if i in bset and i in vset else "bm25" if i in bset else "vector")
                for i, _ in ranked
            }
        out = []
        for idx, score in ranked[:top_k]:
            out.append((self.docs[idx], float(score), tag.get(idx, "")))
        return out
