# 学习助手

基于 FastAPI 的智能学习路径系统，使用苏格拉底式教学法帮助用户循序渐进地掌握任意知识领域。

## 核心功能

- **领域管理**：按需生成学习领域的技能树与知识体系（`domains/`）
- **能力评估**：通过选择题快速定位用户的当前水平和薄弱环节
- **个性化学习**：根据评估结果生成学习路线，并在对话中动态调整教学策略
- **苏格拉底式辅导**：不直接给答案，通过提问引导用户思考
- **进度追踪**：记录学习历史、技能分数、知识盲区和薄弱点
- **知识总结**：自动汇总会话内容，生成阶段性复习材料
- **上下文压缩**：在对话轮数增多时智能压缩历史，控制 LLM 调用成本

## 技术栈

- **后端**：FastAPI + Uvicorn
- **前端**：Jinja2 模板（`templates/index.html`）
- **LLM 接入**：支持通义千问、文心一言、DeepSeek、ChatGPT、Claude 等 10+ 家厂商，通过 `config.json` 切换
- **语言**：Python 3

## 项目结构

```
├── main.py                     # 服务入口
├── config.json                 # LLM 提供商与系统配置（含 API Key，勿提交到仓库）
├── README.md                   # 本文件
├── prompts/                    # LLM Prompt 模板
│   ├── system_prompt.txt       # 苏格拉底导师主提示词
│   ├── domain_generation.txt   # 领域配置生成
│   ├── skill_assessment.txt    # 技能评估问卷
│   ├── topic_assessment.txt    # 主题评估问卷
│   └── topic_roadmap.txt       # 学习路线图生成
├── domains/                    # 学习领域知识库
│   └── {domain_id}/
│       └── skills.json         # 领域技能树与知识点定义
├── src/                        # 后端源码
│   ├── api/                    # RESTful API 路由
│   ├── config.py               # 配置管理
│   ├── domain_generator.py     # 领域/路线图生成
│   ├── domain_manager.py       # 领域数据管理
│   ├── learning_profile.py     # 用户画像与进度
│   ├── llm_client.py           # 大模型客户端
│   ├── prompt_loader.py        # Prompt 模板加载
│   ├── system_prompt_manager.py# 领域 system prompt 维护
│   ├── knowledge_summarizer.py # 知识总结
│   ├── skill_assessor.py       # 能力评估
│   └── context_manager.py      # 上下文压缩
├── templates/                  # Web 页面模板
└── test/                       # 单元测试
```

## 快速开始

1. 安装依赖（请根据实际环境安装）：

   ```bash
   pip install fastapi uvicorn jinja2 aiohttp python-multipart
   ```

2. 配置 LLM：

   复制 `config.example.json` 为 `config.json`，在对应提供商下填入 `api_key`，并将 `active_provider` 改为目标提供商名称。

   > ⚠️ `config.json` 包含敏感凭证，已加入 `.gitignore`，请勿提交到公共仓库。

3. 启动服务：

   ```bash
   python main.py
   ```

   服务默认运行在 `http://localhost:8081`，并会自动打开浏览器。

## 主要 API

| 路径 | 说明 |
| --- | --- |
| `GET /` | Web 首页 |
| `POST /api/domains/generate` | 根据主题生成学习领域配置 |
| `GET /api/domains` | 列出已有领域 |
| `POST /api/assess` | 对指定领域进行能力评估 |
| `POST /api/topics/assess` | 对任意主题进行快速评估 |
| `POST /api/topics/generate-roadmap` | 基于主题与评估结果生成学习路线 |
| `POST /api/chat` | 与苏格拉底导师对话 |
| `POST /api/summarize` | 生成某领域的知识总结 |

## 添加新领域

1. 在 `domains/` 下新建文件夹，命名格式为 `{领域}_{主题}`，例如 `python_object_oriented_programming`。
2. 在该文件夹中创建 `skills.json`，定义核心技能、子技能、知识点分类、阶段与背景字段。
3. 重启服务后即可在首页选择该领域开始学习。

## 注意事项

- 生成新领域配置时 LLM 调用时间较长，已在 `src/domain_generator.py` 中单独延长至 180 秒超时。
- 会话记录、用户画像和知识总结分别保存在 `sessions/`、`profiles/` 和 `domains/{id}/` 中，建议定期备份。
