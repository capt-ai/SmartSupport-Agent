# 项目名称：AI智能客服助手（SmartSupport-Agent）

**GitHub仓库：** https://github.com/capt-ai/SmartSupport-Agent

---

## 一、项目背景

### 业务场景
某电商平台需要智能客服系统，处理用户咨询。传统客服痛点：
- 重复性问题多（订单状态、退货政策、物流查询等）
- 人工客服成本高
- 响应速度慢

### 解决方案
基于LangChain + LangGraph构建AI客服助手，能自动处理80%的常见问题，复杂问题转人工。

---

## 二、系统架构

```
用户消息 → 意图识别 → 工具选择 → 执行工具 → 结果整合 → 生成回答
                ↓
         [记忆管理] ← → [对话历史]
                ↓
         [知识库检索] ← → [企业FAQ]
                ↓
         [工具调用]
           ├── 订单查询（模拟API）
           ├── 物流查询（模拟API）
           ├── 天气查询（真实API）
           ├── 商品搜索（模拟数据库）
           └── 退货政策（知识库）
```

---

## 三、核心功能

### 1. 智能意图识别
- 订单相关："我的订单到哪了"、"什么时候发货"
- 物流查询："快递到哪了"、"什么时候送到"
- 商品咨询："有什么推荐的"、"这个商品怎么样"
- 售后服务："怎么退货"、"退款多久到账"
- 闲聊："你好"、"你是谁"

### 2. 多工具调用
| 工具 | 功能 | 数据来源 |
|------|------|----------|
| order_query | 订单状态查询 | 模拟订单数据库 |
| logistics_query | 物流信息查询 | 模拟物流API |
| product_search | 商品搜索推荐 | 模拟商品数据库 |
| return_policy | 退货政策查询 | 企业知识库RAG |
| weather_query | 天气查询（配送时间参考） | 真实天气API |

### 3. 多轮对话
- 上下文记忆：记住用户之前说过的话
- 状态管理：跟踪对话进度
- 信息追问：缺少必要信息时主动询问

### 4. 可视化界面
- 对话记录展示
- 工具调用过程可视化
- 转人工按钮

---

## 四、技术选型

| 模块 | 技术方案 | 说明 |
|------|----------|------|
| Agent框架 | LangChain + LangGraph | 主流Agent开发框架 |
| 大模型 | 智谱AI GLM-4 / DeepSeek | 国产模型，性价比高 |
| 向量数据库 | ChromaDB | 轻量级，适合demo |
| 向量模型 | BAAI/bge-small-zh-v1.5 | 中文向量模型 |
| Web框架 | Streamlit | 快速构建界面 |
| 记忆管理 | LangChain Memory | 对话历史管理 |

---

## 五、项目结构

```
SmartSupport-Agent/
├── README.md                    # 项目说明
├── requirements.txt             # 依赖
├── .env.example                 # 环境变量示例
├── data/                        # 数据目录
│   ├── orders.json              # 模拟订单数据
│   ├── products.json            # 模拟商品数据
│   ├── logistics.json           # 模拟物流数据
│   └── knowledge/               # 企业知识库
│       ├── 退货政策.txt
│       ├── 配送说明.txt
│       └── 常见问题.txt
├── src/
│   ├── config.py                # 配置管理
│   ├── tools/                   # 工具模块
│   │   ├── __init__.py
│   │   ├── order_tool.py        # 订单查询工具
│   │   ├── logistics_tool.py    # 物流查询工具
│   │   ├── product_tool.py      # 商品搜索工具
│   │   ├── weather_tool.py      # 天气查询工具
│   │   └── knowledge_tool.py    # 知识库检索工具
│   ├── agent/                   # Agent核心
│   │   ├── __init__.py
│   │   ├── graph.py             # LangGraph工作流
│   │   ├── nodes.py             # 节点定义
│   │   └── memory.py            # 记忆管理
│   └── app.py                   # Streamlit应用
└── tests/                       # 测试
    └── test_agent.py
```

---

## 六、核心代码实现

### 1. 配置文件（src/config.py）

```python
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# 项目路径
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
KNOWLEDGE_DIR = DATA_DIR / "knowledge"

# 大模型配置
ZHIPUAI_API_KEY = os.getenv("ZHIPUAI_API_KEY", "")
ZHIPUAI_MODEL = "glm-4-flash"

# 天气API（免费）
WEATHER_API_KEY = os.getenv("WEATHER_API_KEY", "")
WEATHER_API_URL = "https://api.openweathermap.org/data/2.5/weather"

# Agent配置
MAX_ITERATIONS = 5
MEMORY_WINDOW = 10
```

### 2. 工具定义（src/tools/order_tool.py）

```python
from langchain.tools import tool
from typing import Optional
import json
from pathlib import Path

@tool
def query_order(order_id: str) -> str:
    """
    查询订单状态和详情。
    
    Args:
        order_id: 订单编号，格式如 "ORD123456"
    
    Returns:
        订单详情，包括状态、商品、金额、收货地址等
    """
    # 加载模拟数据
    orders_file = Path(__file__).parent.parent.parent / "data" / "orders.json"
    with open(orders_file, "r", encoding="utf-8") as f:
        orders = json.load(f)
    
    # 查找订单
    order = orders.get(order_id)
    if not order:
        return f"未找到订单 {order_id}，请检查订单号是否正确"
    
    # 格式化返回
    status_map = {
        "pending": "待付款",
        "paid": "已付款，待发货",
        "shipped": "已发货，配送中",
        "delivered": "已签收",
        "cancelled": "已取消"
    }
    
    result = f"""
订单号：{order_id}
商品：{order['product_name']}
数量：{order['quantity']}
金额：¥{order['amount']}
状态：{status_map.get(order['status'], order['status'])}
收货地址：{order['address']}
下单时间：{order['created_at']}
"""
    
    if order['status'] == 'shipped':
        result += f"物流单号：{order.get('tracking_no', '暂无')}"
    
    return result

# 工具列表
order_tools = [query_order]
```

### 3. 物流查询工具（src/tools/logistics_tool.py）

```python
from langchain.tools import tool
import json
from pathlib import Path
from datetime import datetime, timedelta
import random

@tool
def query_logistics(tracking_no: str) -> str:
    """
    查询物流配送信息。
    
    Args:
        tracking_no: 物流单号
    
    Returns:
        物流轨迹和预计送达时间
    """
    # 加载模拟数据
    logistics_file = Path(__file__).parent.parent.parent / "data" / "logistics.json"
    with open(logistics_file, "r", encoding="utf-8") as f:
        logistics_data = json.load(f)
    
    # 查找物流信息
    logistics = logistics_data.get(tracking_no)
    if not logistics:
        return f"未找到物流单号 {tracking_no}，请检查单号是否正确"
    
    # 生成物流轨迹
    status = logistics['status']
    courier = logistics['courier']
    
    if status == 'delivered':
        return f"""
物流单号：{tracking_no}
快递公司：{courier}
状态：已签收
签收时间：{logistics['delivered_at']}
签收人：本人
"""
    else:
        # 生成模拟轨迹
        tracks = generate_tracking(status, courier)
        eta = (datetime.now() + timedelta(days=random.randint(1, 2))).strftime("%Y-%m-%d")
        
        result = f"""
物流单号：{tracking_no}
快递公司：{courier}
状态：配送中
预计送达：{eta}

物流轨迹：
{tracks}
"""
        return result

def generate_tracking(status: str, courier: str) -> str:
    """生成模拟物流轨迹"""
    tracks = []
    now = datetime.now()
    
    tracks.append(f"[{now.strftime('%m-%d %H:%M')}] 快件已到达【武汉转运中心】")
    tracks.append(f"[{(now - timedelta(hours=3)).strftime('%m-%d %H:%M')}] 快件已从【北京转运中心】发出")
    tracks.append(f"[{(now - timedelta(hours=12)).strftime('%m-%d %H:%M')}] 快件已到达【北京转运中心】")
    tracks.append(f"[{(now - timedelta(days=1)).strftime('%m-%d %H:%M')}] 【商家】已发货")
    
    return "\n".join(tracks)

logistics_tools = [query_logistics]
```

### 4. 商品搜索工具（src/tools/product_tool.py）

```python
from langchain.tools import tool
from typing import Optional, List
import json
from pathlib import Path

@tool
def search_products(keyword: str, category: Optional[str] = None, max_price: Optional[float] = None) -> str:
    """
    搜索商品信息。
    
    Args:
        keyword: 搜索关键词，如"手机"、"电脑"
        category: 商品分类，可选值：electronics、clothing、food、home
        max_price: 最高价格筛选
    
    Returns:
        匹配的商品列表
    """
    # 加载商品数据
    products_file = Path(__file__).parent.parent.parent / "data" / "products.json"
    with open(products_file, "r", encoding="utf-8") as f:
        products = json.load(f)
    
    # 筛选商品
    results = []
    for product in products:
        # 关键词匹配
        if keyword.lower() not in product['name'].lower() and keyword.lower() not in product.get('description', '').lower():
            continue
        
        # 分类筛选
        if category and product.get('category') != category:
            continue
        
        # 价格筛选
        if max_price and product['price'] > max_price:
            continue
        
        results.append(product)
    
    if not results:
        return f"未找到与 '{keyword}' 相关的商品"
    
    # 格式化输出
    output = f"找到 {len(results)} 个商品：\n\n"
    for i, p in enumerate(results[:5], 1):  # 最多返回5个
        output += f"{i}. {p['name']}\n"
        output += f"   价格：¥{p['price']}\n"
        output += f"   库存：{p['stock']}件\n"
        output += f"   评分：{'⭐' * int(p.get('rating', 4))}\n\n"
    
    return output

product_tools = [search_products]
```

### 5. 知识库工具（src/tools/knowledge_tool.py）

```python
from langchain.tools import tool
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from pathlib import Path

# 全局向量库
_vectorstore = None

def init_vectorstore():
    """初始化向量数据库"""
    global _vectorstore
    if _vectorstore is not None:
        return _vectorstore
    
    knowledge_dir = Path(__file__).parent.parent.parent / "data" / "knowledge"
    vectordb_dir = Path(__file__).parent.parent.parent / "data" / "vectordb"
    
    # 使用ChromaDB内置嵌入
    if vectordb_dir.exists():
        _vectorstore = Chroma(persist_directory=str(vectordb_dir))
    else:
        # 构建向量库
        from langchain_community.document_loaders import DirectoryLoader, TextLoader
        loader = DirectoryLoader(str(knowledge_dir), glob="**/*.txt", loader_cls=TextLoader)
        docs = loader.load()
        _vectorstore = Chroma.from_documents(docs, persist_directory=str(vectordb_dir))
    
    return _vectorstore

@tool
def search_knowledge(query: str) -> str:
    """
    搜索企业知识库，获取退货政策、配送说明等信息。
    
    Args:
        query: 用户问题，如"怎么退货"、"配送范围"
    
    Returns:
        相关政策说明
    """
    vectorstore = init_vectorstore()
    docs = vectorstore.similarity_search(query, k=2)
    
    if not docs:
        return "抱歉，知识库中未找到相关信息，建议转人工客服咨询"
    
    result = "根据企业政策：\n\n"
    for doc in docs:
        result += doc.page_content + "\n\n"
    
    return result

knowledge_tools = [search_knowledge]
```

### 6. Agent工作流（src/agent/graph.py）

```python
from langchain_core.messages import HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from langchain_community.chat_models import ChatZhipuAI
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from typing import TypedDict, Annotated, List
import operator

from config import ZHIPUAI_API_KEY, ZHIPUAI_MODEL
from tools.order_tool import order_tools
from tools.logistics_tool import logistics_tools
from tools.product_tool import product_tools
from tools.knowledge_tool import knowledge_tools

# 定义状态
class AgentState(TypedDict):
    messages: Annotated[List, operator.add]
    tool_calls: List

# 合并所有工具
all_tools = order_tools + logistics_tools + product_tools + knowledge_tools

# 初始化大模型
llm = ChatZhipuAI(
    model=ZHIPUAI_MODEL,
    zhipuai_api_key=ZHIPUAI_API_KEY,
    temperature=0.7
)

# 绑定工具
llm_with_tools = llm.bind_tools(all_tools)

def should_continue(state: AgentState) -> str:
    """判断是否继续调用工具"""
    messages = state["messages"]
    last_message = messages[-1]
    
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return END

def agent_node(state: AgentState) -> dict:
    """Agent推理节点"""
    messages = state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}

# 构建工作流
workflow = StateGraph(AgentState)

# 添加节点
workflow.add_node("agent", agent_node)
workflow.add_node("tools", ToolNode(all_tools))

# 添加边
workflow.set_entry_point("agent")
workflow.add_conditional_edges("agent", should_continue)
workflow.add_edge("tools", "agent")

# 编译
app = workflow.compile()
```

### 7. Streamlit应用（src/app.py）

```python
import streamlit as st
from agent.graph import app as agent_app
from langchain_core.messages import HumanMessage, AIMessage

# 页面配置
st.set_page_config(
    page_title="AI智能客服助手",
    page_icon="🤖",
    layout="wide"
)

# 标题
st.title("🤖 AI智能客服助手")
st.markdown("---")

# 侧边栏说明
with st.sidebar:
    st.header("📋 功能说明")
    st.markdown("""
    我可以帮你：
    - 📦 查询订单状态
    - 🚚 查询物流信息
    - 🛒 搜索商品
    - 📜 查询退货政策
    - 💬 解答常见问题
    
    **示例问题：**
    - 我的订单ORD10001到哪了？
    - 物流单号SF1234567890到哪了
    - 有什么手机推荐
    - 怎么退货
    """)
    
    # 转人工按钮
    if st.button("👤 转人工客服"):
        st.info("正在为您转接人工客服，请稍候...")
    
    # 清空对话
    if st.button("🗑️ 清空对话"):
        st.session_state.messages = []
        st.rerun()

# 初始化对话历史
if "messages" not in st.session_state:
    st.session_state.messages = []

# 显示对话历史
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        
        # 显示工具调用（如果有）
        if "tool_calls" in message:
            with st.expander("🔧 查看工具调用"):
                for call in message["tool_calls"]:
                    st.code(f"{call['name']}({call['args']})", language="python")

# 用户输入
if prompt := st.chat_input("请输入您的问题..."):
    # 显示用户消息
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # 调用Agent
    with st.chat_message("assistant"):
        with st.spinner("思考中..."):
            # 构建消息
            messages = [HumanMessage(content=msg["content"]) if msg["role"] == "user" else AIMessage(content=msg["content"]) for msg in st.session_state.messages]
            
            # 调用工作流
            result = agent_app.invoke({"messages": messages})
            
            # 获取最后一条AI消息
            last_message = result["messages"][-1]
            response = last_message.content
            
            st.markdown(response)
            
            # 保存到历史
            message_data = {"role": "assistant", "content": response}
            if hasattr(last_message, "tool_calls") and last_message.tool_calls:
                message_data["tool_calls"] = [
                    {"name": tc["name"], "args": tc["args"]} 
                    for tc in last_message.tool_calls
                ]
            st.session_state.messages.append(message_data)

# 底部
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #888; font-size: 12px;">
    AI智能客服助手 | 基于 LangChain + LangGraph + 智谱AI | 仅供演示
</div>
""", unsafe_allow_html=True)
```

---

## 七、模拟数据

### orders.json

```json
{
  "ORD10001": {
    "product_name": "iPhone 15 Pro 256GB",
    "quantity": 1,
    "amount": 8999,
    "status": "shipped",
    "address": "武汉市洪山区光谷大道XXX号",
    "created_at": "2026-04-20 14:30:00",
    "tracking_no": "SF1234567890"
  },
  "ORD10002": {
    "product_name": "MacBook Air M3",
    "quantity": 1,
    "amount": 9499,
    "status": "paid",
    "address": "武汉市江汉区解放大道XXX号",
    "created_at": "2026-04-22 10:15:00"
  },
  "ORD10003": {
    "product_name": "AirPods Pro 2",
    "quantity": 2,
    "amount": 3598,
    "status": "delivered",
    "address": "武汉市武昌区中南路XXX号",
    "created_at": "2026-04-18 09:00:00",
    "tracking_no": "YT9876543210"
  },
  "ORD10004": {
    "product_name": "小米14 Ultra",
    "quantity": 1,
    "amount": 6499,
    "status": "pending",
    "address": "武汉市汉阳区汉阳大道XXX号",
    "created_at": "2026-04-23 16:45:00"
  }
}
```

### products.json

```json
[
  {
    "id": "P001",
    "name": "iPhone 15 Pro 256GB",
    "category": "electronics",
    "price": 8999,
    "stock": 50,
    "rating": 4.8,
    "description": "苹果最新旗舰手机，A17 Pro芯片，钛金属边框"
  },
  {
    "id": "P002",
    "name": "MacBook Air M3",
    "category": "electronics",
    "price": 9499,
    "stock": 30,
    "rating": 4.9,
    "description": "搭载M3芯片的轻薄笔记本，续航超长"
  },
  {
    "id": "P003",
    "name": "小米14 Ultra",
    "category": "electronics",
    "price": 6499,
    "stock": 100,
    "rating": 4.7,
    "description": "小米影像旗舰，徕卡四摄，骁龙8 Gen3"
  },
  {
    "id": "P004",
    "name": "华为Mate 60 Pro",
    "category": "electronics",
    "price": 6999,
    "stock": 20,
    "rating": 4.8,
    "description": "华为旗舰，麒麟9000S芯片，卫星通话"
  },
  {
    "id": "P005",
    "name": "AirPods Pro 2",
    "category": "electronics",
    "price": 1799,
    "stock": 200,
    "rating": 4.6,
    "description": "苹果主动降噪耳机，支持空间音频"
  },
  {
    "id": "P006",
    "name": "优衣库联名T恤",
    "category": "clothing",
    "price": 99,
    "stock": 500,
    "rating": 4.5,
    "description": "UT联名款，纯棉材质，舒适透气"
  },
  {
    "id": "P007",
    "name": "三只松鼠坚果礼盒",
    "category": "food",
    "price": 168,
    "stock": 300,
    "rating": 4.7,
    "description": "精选坚果组合，送礼佳品"
  },
  {
    "id": "P008",
    "name": "戴森V15吸尘器",
    "category": "home",
    "price": 5490,
    "stock": 40,
    "rating": 4.9,
    "description": "激光探测灰尘，强力吸尘，续航60分钟"
  }
]
```

### logistics.json

```json
{
  "SF1234567890": {
    "courier": "顺丰速运",
    "status": "shipping",
    "origin": "深圳",
    "destination": "武汉"
  },
  "YT9876543210": {
    "courier": "圆通速递",
    "status": "delivered",
    "delivered_at": "2026-04-21 15:30:00",
    "origin": "杭州",
    "destination": "武汉"
  },
  "JD1112223334": {
    "courier": "京东物流",
    "status": "shipping",
    "origin": "北京",
    "destination": "武汉"
  }
}
```

### knowledge/退货政策.txt

```
【退货政策】

一、退货条件
1. 商品签收后7天内，可申请无理由退货
2. 商品需保持原包装，配件齐全，不影响二次销售
3. 以下商品不支持无理由退货：
   - 定制类商品
   - 生鲜食品
   - 内衣、泳衣等贴身衣物
   - 已激活的电子产品

二、退货流程
1. 登录APP，进入"我的订单" → 选择订单 → 点击"申请退货"
2. 填写退货原因，上传商品照片
3. 等待审核（1-2个工作日）
4. 审核通过后，快递员上门取件或自行寄回
5. 仓库收到商品并验收后，1-3个工作日内退款

三、退款方式
- 原支付方式退回：3-7个工作日到账
- 退至余额：即时到账

四、退货运费
- 商品质量问题：平台承担运费
- 无理由退货：买家承担运费
```

### knowledge/配送说明.txt

```
【配送说明】

一、配送范围
全国大部分地区均可配送，偏远地区可能需要额外时间。

二、配送时效
- 一线城市：1-2天
- 二三线城市：2-3天
- 偏远地区：3-7天

三、配送时间
- 工作日：9:00-21:00
- 周末：10:00-18:00

四、配送费用
- 订单金额≥99元：免运费
- 订单金额<99元：运费10元

五、配送方式
- 顺丰速运（贵重商品）
- 圆通、中通、韵达（普通商品）
- 京东物流（京东自营商品）
- 同城配送（部分地区支持）
```

---

## 八、requirements.txt

```
langchain>=0.1.0
langchain-core>=0.1.0
langchain-community>=0.0.10
langgraph>=0.0.20
langchain-openai>=0.1.0
zhipuai>=2.0.0
chromadb>=0.4.22
streamlit>=1.30.0
python-dotenv>=1.0.0
```

---

## 九、README模板

```markdown
# AI智能客服助手（SmartSupport-Agent）

基于 LangChain + LangGraph 构建的智能客服系统，支持多工具调用、多轮对话、知识库检索。

## 功能特点

- ✅ 智能意图识别
- ✅ 多工具调用（订单查询、物流查询、商品搜索、知识库检索）
- ✅ 多轮对话与记忆管理
- ✅ 可视化对话界面
- ✅ 工具调用过程可追溯

## 技术栈

- Agent框架：LangChain + LangGraph
- 大模型：智谱AI GLM-4
- 向量数据库：ChromaDB
- Web框架：Streamlit

## 快速开始

1. 安装依赖
```bash
pip install -r requirements.txt
```

2. 配置环境变量
```bash
cp .env.example .env
# 编辑 .env 填入你的 ZHIPUAI_API_KEY
```

3. 运行应用
```bash
cd src
streamlit run app.py
```

## 示例对话

```
用户：我的订单ORD10001到哪了？
助手：订单号：ORD10001
商品：iPhone 15 Pro 256GB
状态：已发货，配送中
物流单号：SF1234567890
预计送达：明天

用户：怎么退货？
助手：根据企业政策：
商品签收后7天内，可申请无理由退货...
```

## 项目结构

（略，见上文）

## 致谢

- LangChain
- LangGraph
- 智谱AI
```

---

## 十、开发计划

### Day 1：基础搭建
- [ ] 创建项目结构和配置文件
- [ ] 实现订单查询、物流查询、商品搜索工具
- [ ] 创建模拟数据

### Day 2：知识库 + Agent
- [ ] 实现知识库检索工具
- [ ] 搭建LangGraph工作流
- [ ] 测试Agent推理

### Day 3：界面 + 完善
- [ ] 开发Streamlit界面
- [ ] 添加对话历史和工具调用可视化
- [ ] 测试各种场景
- [ ] 编写README，上传GitHub

---

## 十一、面试要点

面试时可以重点讲：

1. **为什么选LangGraph而不是纯LangChain Agent？**
   - LangGraph支持更复杂的状态管理和循环逻辑
   - 可以可视化工作流，便于调试

2. **如何处理工具调用失败？**
   - 添加fallback机制
   - 记录日志并提示用户

3. **如何优化Agent响应速度？**
   - 减少不必要的工具调用
   - 缓存常见问题的答案

4. **如何评估Agent效果？**
   - 准备测试用例集
   - 统计准确率、响应时间

---

准备好开始了吗？有任何问题随时问我！
