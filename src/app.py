import streamlit as st
import sys
import os
from pathlib import Path

# 将当前目录和 src 目录添加到路径
current_dir = Path(__file__).parent
sys.path.append(str(current_dir))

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
            messages = []
            for msg in st.session_state.messages:
                if msg["role"] == "user":
                    messages.append(HumanMessage(content=msg["content"]))
                else:
                    messages.append(AIMessage(content=msg["content"]))
            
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
