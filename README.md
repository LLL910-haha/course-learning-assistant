# 面向研究生多课程学习的 RAG 与工具增强型助手

> 本项目为浙江树人学院《人工智能及其应用》研究生课程期末大作业。

## 项目简介

面向研究生日常课程学习，覆盖本学期 8 门专业技术课的自建概念知识库，提供带出处引用的课程问答、跨课概念对比、范围澄清与越权/编造请求拒答。系统承接实验四（工具增强型智能体）的 Agent Loop、工具调用、记忆与反思机制，并新增 RAG 知识库、Web 交互界面、多轮会话记忆与结果可视化 4 项机制。

覆盖课程：人工智能及其应用、模式识别与机器学习、神经网络与深度学习、计算机视觉、现代信号处理、无线传感网及 RFID 技术、数据挖掘与知识获取、高级算法分析与设计。

## 环境依赖

- Python 3.13
- 依赖包：`fastapi`、`uvicorn`、`requests`、`numpy`
- 本地大模型：Ollama 0.40.22，生成模型 `qwen3.5:latest`（9B，Q4_K_M）
- 向量通道：默认本地 TF-IDF 向量（无需额外下载，离线可复跑）；如需神经向量，拉取 `nomic-embed-text` 后设环境变量 `USE_OLLAMA_EMBED=1`

安装依赖：

```bash
python -m pip install fastapi uvicorn requests numpy
```

启动本地模型（若未运行）：

```bash
ollama serve
ollama pull qwen3.5:latest
```

## 一键启动

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

浏览器访问 `http://127.0.0.1:8000`。健康检查：`http://127.0.0.1:8000/api/health`。

## 功能说明

1. **课程知识 RAG 问答（M1）**：BM25 + TF-IDF 向量混合检索（RRF 融合），返回 Top-4 带 `source` 的概念卡，提示词约束按 `[编号]` 引用，抑制编造。
2. **意图路由与防越权**：规则优先判定 `qa / diagnose / compliance / review / out_of_scope`，对诱导编造出处、索取未授权内容、索取个人信息直接拒答。
3. **多轮会话记忆与结果可视化（M2）**：保留最近 6 轮历史消解指代；Web 界面展示引用编号、命中来源、意图、耗时与 token。
4. **反思/错误恢复**：当答复缺少出处引用且非拒答时，触发一次带证据重试，并记录到轨迹。

Web 界面支持切换检索模式（混合 / 纯向量 / 纯关键词）、开关 RAG，用于交互式对照演示。

## 目录结构

```
.
├── app/
│   ├── config.py       # 路径与模型参数
│   ├── llm.py          # Ollama 生成与向量接口
│   ├── rag.py          # BM25 + TF-IDF 向量混合检索、RRF 融合
│   ├── tools.py        # 结构化工具集
│   ├── agent.py        # 意图路由 + Agent Loop + 记忆 + 反思
│   └── main.py         # FastAPI 服务
├── static/index.html   # Web 交互界面
├── data/
│   ├── build_corpus.py # 生成 8 门课 48 张概念卡
│   ├── corpus.json     # 知识库（自建，逐条带 source）
│   ├── build_eval_set.py
│   └── eval_set.jsonl  # 自建评测集 24 条（正常12/边界6/失败6）
├── eval/run_eval.py    # 评测与消融脚本
└── eval_results/       # 评测明细、汇总与结果图
```

## 复现评测

```bash
python data/build_corpus.py
python data/build_eval_set.py
python eval/run_eval.py
python eval/make_charts.py
```

评测在 24 条自建样本上对比三组配置：A（无 RAG，仅提示工程）、B（纯向量 RAG）、C（混合检索完整系统），输出检索命中率、任务完成率、忠实引用率、幻觉率、平均响应时长与平均 token。

## 数据合规说明

知识库与评测集均为自建，内容为公开学科常识的概念整理，逐条标注 `source`，不含个人课表、课堂笔记原文、他人成绩或受版权保护的课件全文；设计上无个人信息需要脱敏。
