from langchain_core.messages import HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from langchain_community.chat_models import ChatZhipuAI
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from typing import TypedDict, Annotated, List
import operator
import sys
import os

# 将 src 目录添加到路径，以便导入 tools 和 config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import ZHIPUAI_API_KEY, ZHIPUAI_MODEL
from tools.order_tool import order_tools
from tools.logistics_tool import logistics_tools
from tools.product_tool import product_tools
from tools.knowledge_tool import knowledge_tools

# 定义状态
class AgentState(TypedDict):
    messages: Annotated[List, operator.add]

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
