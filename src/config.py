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
