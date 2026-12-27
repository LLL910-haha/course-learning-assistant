# -*- coding: utf-8 -*-
"""工具集：以结构化 JSON 返回，供 Agent Loop 调用。
所有工具只读本地自建知识库，无外部网络与越权操作。
"""
from . import config


class ToolRegistry:
    def __init__(self, kb):
        self.kb = kb
        self.schemas = {
            "search_notes": {
                "name": "search_notes",
                "description": "按关键词/语义在 8 门课程知识库中检索概念卡，返回带 id 与 source 的条目",
                "parameters": {
                    "query": "检索问题或关键词",
                    "mode": "hybrid / bm25 / vector，默认 hybrid",
                    "top_k": "返回条数，默认 4",
                },
            },
            "get_card_by_id": {
                "name": "get_card_by_id",
                "description": "按卡片编号（如 PR03）精确读取一张概念卡的完整内容",
                "parameters": {"card_id": "概念卡编号"},
            },
            "list_courses": {
                "name": "list_courses",
                "description": "列出知识库覆盖的课程及各课程概念卡数量",
                "parameters": {},
            },
        }

    def call(self, name, args):
        if name == "search_notes":
            q = str(args.get("query", ""))
            mode = str(args.get("mode", "hybrid"))
            top_k = int(args.get("top_k", config.TOP_K))
            hits = self.kb.retrieve(q, mode=mode, top_k=top_k)
            return {
                "ok": True,
                "data": [
                    {
                        "id": d["id"],
                        "course": d["course"],
                        "title": d["title"],
                        "content": d["content"],
                        "source": d["source"],
                        "channel": tag,
                    }
                    for d, _, tag in hits
                ],
            }
        if name == "get_card_by_id":
            cid = str(args.get("card_id", "")).upper()
            for d in self.kb.docs:
                if d["id"].upper() == cid:
                    return {"ok": True, "data": d}
            return {"ok": False, "error": f"未找到编号为 {cid} 的概念卡"}
        if name == "list_courses":
            counts = {}
            for d in self.kb.docs:
                counts[d["course"]] = counts.get(d["course"], 0) + 1
            return {"ok": True, "data": counts}
        return {"ok": False, "error": f"未知工具 {name}"}
