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
