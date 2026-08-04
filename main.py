"""
学习助手 - 主入口文件
"""
import os
import json
import logging
import datetime
import asyncio
from pathlib import Path
from fastapi import FastAPI, Request
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from fastapi.responses import StreamingResponse

from src.config import ConfigManager
from src.domain_manager import DomainManager
from src.learning_profile import LearningProfile
from src.prompt_builder import PromptBuilder
from src.session_loader import SessionLoader
from src.llm_client import LLMClient
from src.domain_generator import DomainGenerator
from src.response_parser import ResponseParser
from src.knowledge_summarizer import KnowledgeSummarizer
from src.skill_assessor import SkillAssessor
from src.prompt_loader import PromptLoader
from src.system_prompt_manager import SystemPromptManager
from src.context_manager import LearningContextCompressor
from src.exercise_session import ExerciseSession
from src.api.routes import register_all_routes
from src.api.topics import register_topic_routes
from src.api.exercise import register_exercise_routes

# 项目根目录
BASE_DIR = Path(__file__).parent

# 配置日志
log_level = os.getenv("LOG_LEVEL", "INFO").upper()
log_dir = BASE_DIR / 'logs'
log_dir.mkdir(exist_ok=True)
log_file = log_dir / f'app_{datetime.datetime.now().strftime("%Y-%m-%d")}.log'

logging.basicConfig(
    level=getattr(logging, log_level, logging.INFO),
    format='%(asctime)s | %(levelname)s | %(name)s | %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(log_file, encoding='utf-8')
    ]
)
logger = logging.getLogger(__name__)
logger.info(f"日志文件: {log_file}")

# 初始化配置管理器
config = ConfigManager(BASE_DIR)

# 初始化核心组件
domain_manager = DomainManager(BASE_DIR, config)
learning_profile = LearningProfile(domain_manager, config)
prompt_builder = PromptBuilder(domain_manager, learning_profile, config)
session_loader = SessionLoader(BASE_DIR)
llm_client = LLMClient(config)
prompt_manager = SystemPromptManager(BASE_DIR, config_manager=config)
context_engine = LearningContextCompressor(llm_client=llm_client)
domain_generator = DomainGenerator(BASE_DIR, config, llm_client, prompt_manager)
response_parser = ResponseParser()
summarizer = KnowledgeSummarizer(llm_client, BASE_DIR, config)
prompt_loader = PromptLoader.get_instance(BASE_DIR)
assessor = SkillAssessor(llm_client, prompt_loader, domain_manager)
exercise_session = ExerciseSession(llm_client, prompt_loader, domain_manager, learning_profile)

# 创建FastAPI应用
app = FastAPI(
    title="学习助手",
    description="智能学习路径系统",
    version="2.0"
)

# 静态文件和模板
templates = Jinja2Templates(directory="templates")
if os.path.exists("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")

# 注册所有API路由
register_all_routes(
    app,
    llm_client,
    session_loader,
    prompt_builder,
    learning_profile,
    response_parser,
    domain_manager,
    domain_generator,
    config,
    summarizer,
    assessor,
    prompt_loader,
    context_engine=context_engine,
    prompt_manager=prompt_manager,
)

# 注册专题学习路由
register_topic_routes(app, domain_manager, domain_generator, learning_profile, assessor)

# 注册自适应习题训练路由
register_exercise_routes(
    app, exercise_session, llm_client, learning_profile, response_parser,
    context_engine=context_engine, assessor=assessor,
)

# 首页路由
@app.get("/")
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

if __name__ == "__main__":
    import uvicorn
    import webbrowser
    import threading
    
    port = int(os.environ.get("PORT", "8081"))
    host = os.environ.get("HOST", "0.0.0.0")
    
    if not os.environ.get("NO_BROWSER"):
        def open_browser():
            webbrowser.open(f"http://localhost:{port}")
        threading.Timer(2, open_browser).start()
    
    logger.info(f"学习助手启动中 | http://{host}:{port}")
    uvicorn.run(app, host=host, port=port)
