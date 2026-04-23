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
