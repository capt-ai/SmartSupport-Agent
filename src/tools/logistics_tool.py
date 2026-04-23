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
