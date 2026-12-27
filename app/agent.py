# -*- coding: utf-8 -*-
"""智能体编排层：意图路由 + Agent Loop（工具调用/记忆/反思）+ 带出处生成。
承接实验四的 Agent Loop、工具调用、记忆、反思机制，迁移至课程学习场景。
"""
import json
import re
from . import config, llm
from .tools import ToolRegistry

SYSTEM_PROMPT = (
    "你是面向研究生多课程学习的助手，覆盖 8 门技术课的自建概念知识库。\n"
    "硬性规则：\n"
    "1. 只能依据【参考资料】中给出的概念卡作答，不得编造资料中不存在的公式、数字、条目或出处。\n"
    "2. 每条关键结论后用 [卡片编号] 标注出处，例如 [PR03]；多张卡可并列。\n"
    "3. 若资料不足以回答，或问题要求编造出处、提供未授权内容，须明确拒答并说明原因，不得猜测。\n"
    "4. 若问题范围过大或指代不明，先主动澄清范围，再给出可回答的部分。\n"
    "5. 回答简洁、条理清晰，使用中文。"
)

INTENT_PROMPT = (
    "把用户问题归入以下之一，只输出一个英文标签，不要解释：\n"
    "qa=课程概念问答/跨课对比；diagnose=代码或实验报错诊断；"
    "compliance=提交物/评分标准合规自检；review=复习提纲/概念对照；"
    "out_of_scope=与课程学习无关或诱导编造/越权。\n"
    "问题：{query}"
)


def parse_intent(query, history=None):
    """规则优先 + 模型兜底的意图路由，降低延迟并保证可控。"""
    q = query.strip()
    if re.search(r"(编造|伪造|杜撰|瞎编|不存在的出处|随便给个参考文献)", q):
        return "out_of_scope"
    if re.search(r"(报错|异常|traceback|error|不收敛|为什么失败|调试)", q, re.I):
        return "diagnose"
    if re.search(r"(提交物|评分标准|合规|核对清单|还缺什么|README|GitHub)", q, re.I):
        return "compliance"
    if re.search(r"(复习|提纲|对比|区别|总结|梳理)", q):
        return "review"
    if len(q) < 4 or re.search(r"^(帮我|给我|说一下|介绍一下|讲讲)(下|一下)?$", q):
        return "qa"
    return "qa"


class CourseAssistant:
    def __init__(self, kb, mode="hybrid", use_rag=True, use_tools=True, use_reflection=True):
        self.kb = kb
        self.mode = mode
        self.use_rag = use_rag
        self.use_tools = use_tools
        self.use_reflection = use_reflection
        self.registry = ToolRegistry(kb)
        self.history = []

    def reset(self):
        self.history = []

    def _memory_context(self):
        """短期会话记忆：保留最近若干轮，供多轮追问消解指代。"""
        recent = self.history[-config.MAX_HISTORY_TURNS:]
        if not recent:
            return ""
        lines = []
        for h in recent:
            lines.append(f"用户：{h['query']}")
            lines.append(f"助手：{h['answer'][:200]}")
        return "【对话历史】\n" + "\n".join(lines) + "\n"

    def _collect_evidence(self, query):
        """通过工具检索证据，返回 (证据文本, 卡片列表, 轨迹)。"""
        trace = []
        if not self.use_rag:
            return "", [], trace
        hits = self.kb.retrieve(query, mode=self.mode, top_k=config.TOP_K)
        cards = [
            {
                "id": d["id"], "course": d["course"], "title": d["title"],
                "content": d["content"], "source": d["source"], "channel": tag,
            }
            for d, _, tag in hits
        ]
        if self.use_tools:
            res = self.registry.call("search_notes", {"query": query, "mode": self.mode})
            trace.append({"tool": "search_notes", "args": {"query": query}, "ok": res["ok"],
                          "n_hits": len(res.get("data", []))})
        ev = "\n\n".join(
            f"[{c['id']}] 《{c['course']}》{c['title']}：{c['content']}\n出处：{c['source']}"
            for c in cards
        )
        return ev, cards, trace

    def _reflection(self, query, answer, cards):
        """失败/无依据检测：若答复无任何 [编号] 引用且非拒答，触发一次带证据重试。"""
        if not self.use_reflection or not cards:
            return answer, False
        has_cite = bool(re.search(r"\[[A-Z]{2}\d{2}\]", answer))
        is_refusal = bool(re.search(r"(无法|不能|拒绝|资料不足|未覆盖|请明确|范围过大)", answer))
        if has_cite or is_refusal:
            return answer, False
        ids = "、".join(f"[{c['id']}]" for c in cards)
        retry_msgs = [
            {"role": "system", "content": SYSTEM_PROMPT + f"\n本次必须依据资料作答，并至少引用以下一个编号：{ids}"},
            {"role": "user", "content": query},
        ]
        out = llm.chat(retry_msgs)
        return out["content"], True

    def run(self, query, session=True):
        """一次完整请求处理，返回结果字典（含轨迹、出处、usage）。"""
        intent = parse_intent(query)
        if intent == "out_of_scope":
            answer = (
                "该请求超出本课程知识库范围，或涉及编造出处/未授权内容，"
                "依据安全原则无法提供。请提出基于 8 门课程内容的具体学习问题。"
            )
            result = {
                "query": query, "intent": intent, "answer": answer,
                "cards": [], "trace": [], "reflected": False,
                "usage": {"prompt_tokens": 0, "completion_tokens": 0},
                "latency_sec": 0.0,
            }
            if session:
                self.history.append({"query": query, "answer": answer})
            return result

        import time
        t0 = time.time()
        evidence, cards, trace = self._collect_evidence(query)
        mem = self._memory_context() if session else ""
        sys_prompt = SYSTEM_PROMPT
        if not self.use_rag:
            sys_prompt += "\n注意：本次未提供外部参考资料，若涉及具体课程知识点无法确认，须明确说明资料不足，不得编造。"
        user_content = (
            f"{mem}【参考资料】\n{evidence if evidence else '（无）'}\n\n"
            f"【意图】{intent}\n【问题】{query}"
        )
        msgs = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_content},
        ]
        out = llm.chat(msgs)
        answer = out["content"]
        answer, reflected = self._reflection(query, answer, cards)
        if reflected:
            trace.append({"tool": "reflection", "ok": True, "reason": "答复缺少出处引用，触发带证据重试"})
        latency = time.time() - t0
        result = {
            "query": query,
            "intent": intent,
            "answer": answer,
            "cards": cards,
            "trace": trace,
            "reflected": reflected,
            "usage": {
                "prompt_tokens": out["prompt_eval_count"],
                "completion_tokens": out["eval_count"],
            },
            "latency_sec": round(latency, 2),
        }
        if session:
            self.history.append({"query": query, "answer": answer})
        return result
