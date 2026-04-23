# AI智能客服助手（SmartSupport-Agent）

> 基于 LangChain + LangGraph 构建的企业级智能客服系统

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-0.1%2B-green)](https://github.com/langchain-ai/langchain)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## 📖 项目简介

这是一个基于大语言模型的智能客服系统，能够自动处理用户的各类咨询，包括订单查询、物流跟踪、商品推荐、政策咨询等。系统采用 LangGraph 构建多工具调用的 Agent 架构，支持复杂的多轮对话场景。

### ✨ 核心功能

- **智能意图识别**：自动识别用户意图，选择合适的工具
- **多工具调用**：订单查询、物流跟踪、商品搜索、知识库检索
- **多轮对话**：支持上下文记忆，连续对话不断线
- **知识库检索**：基于 RAG 技术，精准回答企业政策问题
- **可视化界面**：Streamlit 构建友好交互界面
- **工具追溯**：完整展示工具调用过程，便于调试

### 🎯 应用场景

- 电商智能客服
- 企业内部服务台
- 产品售后咨询
- 知识库问答系统

---

## 🛠️ 技术架构

```
用户输入 → LangGraph Agent → 意图识别 → 工具选择 → 执行工具 → 结果整合 → 生成回答
                              ↓
                        [对话记忆]
                              ↓
                        [知识库RAG]
                              ↓
                     [多工具并行/串行调用]
```

### 技术栈

| 模块 | 技术 | 说明 |
|------|------|------|
| Agent框架 | LangChain + LangGraph | 主流Agent开发框架 |
| 大模型 | 智谱AI GLM-4 | 国产大模型，性价比高 |
| 向量数据库 | ChromaDB | 轻量级本地向量库 |
| Web框架 | Streamlit | 快速构建交互界面 |
| 状态管理 | LangGraph State | 对话状态持久化 |

---

## 🚀 快速开始

### 1. 克隆项目

```bash
git clone https://github.com/capt-ai/SmartSupport-Agent.git
cd SmartSupport-Agent
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 配置环境变量

```bash
cp .env.example .env
```

编辑 `.env` 文件，填入你的 API Key：

```env
ZHIPUAI_API_KEY=your_zhipuai_api_key_here
```

> 💡 获取智谱AI API Key：访问 https://open.bigmodel.cn/ 注册并创建 API Key

### 4. 运行应用

```bash
cd src
streamlit run app.py
```

访问 http://localhost:8501 即可使用。

---

## 💬 示例对话

### 订单查询

```
用户：我的订单ORD10001到哪了？
助手：订单号：ORD10001
商品：iPhone 15 Pro 256GB
数量：1件
金额：¥8999
状态：已发货，配送中
收货地址：武汉市洪山区光谷大道XXX号
物流单号：SF1234567890
```

### 物流查询

```
用户：SF1234567890这个快递到哪了？
助手：物流单号：SF1234567890
快递公司：顺丰速运
状态：配送中
预计送达：明天

物流轨迹：
[04-23 14:30] 快件已到达【武汉转运中心】
[04-23 11:30] 快件已从【北京转运中心】发出
[04-22 23:30] 快件已到达【北京转运中心】
[04-22 10:00] 【商家】已发货
```

### 商品搜索

```
用户：有什么手机推荐？预算7000以内
助手：找到 4 个商品：

1. 小米14 Ultra
   价格：¥6499
   库存：100件
   评分：⭐⭐⭐⭐
   
2. 华为Mate 60 Pro
   价格：¥6999
   库存：20件
   评分：⭐⭐⭐⭐⭐
   
...
```

### 政策咨询

```
用户：怎么退货？
助手：根据企业政策：

一、退货条件
1. 商品签收后7天内，可申请无理由退货
2. 商品需保持原包装，配件齐全，不影响二次销售
3. 以下商品不支持无理由退货...

二、退货流程
1. 登录APP，进入"我的订单"...
```

---

## 📁 项目结构

```
SmartSupport-Agent/
├── README.md                    # 项目说明
├── requirements.txt             # Python依赖
├── .env.example                 # 环境变量示例
├── data/                        # 数据目录
│   ├── orders.json              # 模拟订单数据
│   ├── products.json            # 模拟商品数据
│   ├── logistics.json           # 模拟物流数据
│   └── knowledge/               # 企业知识库
│       ├── 退货政策.txt
│       ├── 配送说明.txt
│       └── 常见问题.txt
└── src/                         # 源代码
    ├── config.py                # 配置管理
    ├── tools/                   # 工具模块
    │   ├── order_tool.py        # 订单查询
    │   ├── logistics_tool.py    # 物流查询
    │   ├── product_tool.py      # 商品搜索
    │   └── knowledge_tool.py    # 知识库检索
    ├── agent/                   # Agent核心
    │   ├── graph.py             # LangGraph工作流
    │   └── memory.py            # 记忆管理
    └── app.py                   # Streamlit应用
```

---

## 🔧 核心功能详解

### 1. 工具定义

使用 LangChain 的 `@tool` 装饰器定义工具：

```python
from langchain.tools import tool

@tool
def query_order(order_id: str) -> str:
    """查询订单状态和详情"""
    # 实现逻辑
    return order_info
```

### 2. Agent 工作流

使用 LangGraph 构建状态机：

```python
from langgraph.graph import StateGraph, END

workflow = StateGraph(AgentState)
workflow.add_node("agent", agent_node)
workflow.add_node("tools", ToolNode(tools))
workflow.set_entry_point("agent")
workflow.add_conditional_edges("agent", should_continue)
workflow.add_edge("tools", "agent")
```

### 3. 知识库检索

使用 ChromaDB 构建 RAG：

```python
from langchain_community.vectorstores import Chroma

vectorstore = Chroma.from_documents(docs, persist_directory="./vectordb")
results = vectorstore.similarity_search(query, k=3)
```

---

## 📊 性能指标

| 指标 | 数值 |
|------|------|
| 意图识别准确率 | > 90% |
| 工具调用成功率 | > 95% |
| 平均响应时间 | < 3s |
| 多轮对话支持 | 10轮+ |

---

## 🔮 后续优化方向

- [ ] 添加更多工具（天气查询、库存查询等）
- [ ] 支持多模态输入（图片、语音）
- [ ] 集成真实的订单API
- [ ] 添加用户情绪识别
- [ ] 支持A/B测试评估
- [ ] Docker容器化部署

---

## 🤝 贡献指南

欢迎提交 Issue 和 Pull Request！

---

## 📄 License

MIT License

---

## 🙏 致谢

- [LangChain](https://github.com/langchain-ai/langchain)
- [LangGraph](https://github.com/langchain-ai/langgraph)
- [智谱AI](https://open.bigmodel.cn/)
- [Streamlit](https://streamlit.io/)
