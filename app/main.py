# -*- coding: utf-8 -*-
"""FastAPI Web 服务：课程学习助手。"""
import os
import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from . import config
from .rag import KnowledgeBase
from .agent import CourseAssistant

app = FastAPI(title="研究生多课程学习助手", version="1.0.0")
kb = KnowledgeBase()
assistant = CourseAssistant(kb, mode="hybrid", use_rag=True, use_tools=True, use_reflection=True)

STATIC_DIR = os.path.join(config.BASE_DIR, "static")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class Query(BaseModel):
    query: str
    mode: str = "hybrid"
    use_rag: bool = True
    reset: bool = False


@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(STATIC_DIR, "index.html"), encoding="utf-8") as f:
        return f.read()


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "docs": len(kb.docs),
        "courses": sorted(set(d["course"] for d in kb.docs)),
        "embed_ready": kb.embed_ready,
        "gen_model": config.GEN_MODEL,
        "embed_model": config.EMBED_MODEL,
    }


@app.post("/api/chat")
def chat(q: Query):
    if q.reset:
        assistant.reset()
    assistant.mode = q.mode
    assistant.use_rag = q.use_rag
    return assistant.run(q.query)


if __name__ == "__main__":
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=False)
