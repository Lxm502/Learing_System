# 学习助手 v1.1.0

基于 FastAPI 的智能学习路径系统，使用苏格拉底式教学法帮助用户循序渐进地掌握任意知识领域。

**当前版本：1.1.0**

## 核心功能

- **领域管理**：按需生成学习领域的技能树与知识体系（`domains/`）
- **能力评估**：通过选择题快速定位用户的当前水平和薄弱环节
- **个性化学习**：根据评估结果生成学习路线，并在对话中动态调整教学策略
- **苏格拉底式辅导**：不直接给答案，通过提问引导用户思考
- **自适应习题训练**：以「线索逐条揭示 + 阶梯式引导」为核心的思维训练模式，支持题库双轨出题、三层去重、状态机驱动的多轮收敛、断点恢复与自由知识点评估（详见下文）
- **进度追踪**：记录学习历史、技能分数、知识盲区和薄弱点
- **知识总结**：自动汇总会话内容，生成阶段性复习材料
- **上下文压缩**：在对话轮数增多时智能压缩历史，控制 LLM 调用成本

## 技术栈

- **后端**：FastAPI + Uvicorn
- **前端**：Jinja2 模板（`templates/index.html`）
- **LLM 接入**：支持通义千问、文心一言、豆包、DeepSeek、腾讯元宝、智谱 AI、MiniMax、Gemini、ChatGPT、Claude、Kimi、小米等 12 家厂商，通过 `config.json` 切换
- **语言**：Python 3

## 项目结构

```
├── main.py                     # 服务入口
├── config.json                 # LLM 提供商与系统配置（含 API Key，勿提交到仓库）
├── config.example.json         # config.json 模板（可提交到仓库）
├── providers_defaults.json     # 各 LLM 厂商默认配置
├── README.md                   # 本文件
├── prompts/                    # LLM Prompt 模板
│   ├── system_prompt.txt       # 苏格拉底导师主提示词
│   ├── domain_generation.txt   # 领域配置生成
│   ├── skill_assessment.txt    # 技能评估问卷
│   ├── topic_assessment.txt    # 主题评估问卷（支持自由知识点）
│   ├── topic_roadmap.txt       # 学习路线图生成
│   ├── exercise_generation.txt          # 训练出题：应用题模板（LLM 兜底出题）
│   ├── exercise_generation_concept.txt  # 训练出题：概念辨析题模板（焦点含概念性关键词时启用）
│   └── exercise_training.txt   # 训练引导：苏格拉底式逐轮引导 + 状态机推进
├── domains/                    # 学习领域知识库
│   └── {domain_id}/
│       ├── skills.json         # 领域技能树与知识点定义
│       └── exercises/          # （可选）人工题库，每题一个 JSON 文件
├── src/                        # 后端源码
│   ├── api/                    # RESTful API 路由
│   │   ├── routes.py           # 路由统一注册
│   │   ├── chat.py             # 对话接口
│   │   ├── domains.py          # 领域生成与管理
│   │   ├── topics.py           # 主题评估与路线
│   │   ├── exercise.py         # 自适应习题训练（出题/引导/状态/放弃/自由评估）
│   │   ├── summary.py          # 知识总结
│   │   ├── progress.py         # 学习进度
│   │   ├── settings.py         # 系统设置与模型提供商
│   │   ├── messages.py         # 消息历史
│   │   └── knowledge_points.py # 知识点管理
│   ├── config.py               # 配置管理
│   ├── domain_generator.py     # 领域/路线图生成
│   ├── domain_manager.py       # 领域数据管理
│   ├── learning_profile.py     # 用户画像与进度（含 training_state、topic_assessments）
│   ├── exercise_session.py     # 自适应训练核心：双轨出题/三层去重/状态机/线索隔离
│   ├── llm_client.py           # 大模型客户端
│   ├── prompt_builder.py       # Prompt 组装
│   ├── prompt_loader.py        # Prompt 模板加载
│   ├── response_parser.py      # 响应解析
│   ├── session_loader.py       # 会话记录加载
│   ├── system_prompt_manager.py# 领域 system prompt 维护
│   ├── knowledge_summarizer.py # 知识总结
│   ├── skill_assessor.py       # 能力评估（含自由知识点评估）
│   ├── context_manager.py      # 上下文压缩
│   └── context_engine.py       # 上下文处理引擎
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
| `GET /api/settings` | 获取系统设置 |
| `POST /api/settings` | 更新系统设置 |
| `GET /api/providers` | 获取模型提供商列表 |
| `POST /api/providers/switch` | 切换当前模型提供商 |
| `GET /api/progress` | 获取整体学习进度 |
| `GET /api/progress/{domain_id}` | 获取指定领域学习进度 |
| `POST /api/exercise/start` | 开始训练：选题/出题，返回题面（支持 `topic_focus` 焦点出题） |
| `POST /api/exercise/chat` | 训练引导 SSE 流式端点（提交本轮作答） |
| `POST /api/exercise/next` | 下一题（重新选题并重置状态机） |
| `GET /api/exercise/status` | 当前训练状态机快照（已剔除参考答案） |
| `POST /api/exercise/abandon` | 放弃当前训练，清理后端 `training_state` |
| `POST /api/exercise/assess-topic` | 针对自由知识点生成评估问卷 |
| `POST /api/exercise/submit-topic-assessment` | 提交自由知识点评估答案并写入画像 |

## 自适应习题训练

自适应习题训练是 v1.1.0 新增的子功能，定位为「思维框架训练」而非知识记忆。系统通过逐条揭示线索、阶梯式提问引导用户自己重建推理链路，并在多轮交互中动态判定掌握程度。核心实现位于 [src/exercise_session.py](file:///c:/Users/99569/study/Learning%20system/src/exercise_session.py) 与 [src/api/exercise.py](file:///c:/Users/99569/study/Learning%20system/src/api/exercise.py)。

### 训练入口流程

点击首页「🎯 自适应训练」按钮后，前端弹出入口面板（`showTrainingEntryModal`），用户可选择：

1. **进行评估**：输入要训练的知识点 → 调用 `/api/exercise/assess-topic` 生成评估问卷 → 答题后调用 `/api/exercise/submit-topic-assessment` 写入画像 → 基于更新后的画像出题训练。
2. **不进行评估**：直接出题训练（不输入知识点时基于历史画像薄弱点出题）。

进入训练前若检测到未完成的 `training_state`，前端会提示「恢复」或「放弃」，支持断点续训。

### 出题：双轨制与三层去重

出题采用「人工题库优先 + LLM 即时出题兜底」的双轨制（`pick_exercise`）：

- **题库优先**：从 `domains/{domain_id}/exercises/*.json` 加载匹配目标技能的题目；题库为空或无匹配时转 LLM 兜底。
- **LLM 兜底**：根据训练焦点（`topic_focus`）智能选择模板——焦点含「定义/区别/原理/辨析」等概念性关键词时走 `exercise_generation_concept.txt`（概念辨析题），其余走 `exercise_generation.txt`（应用题）。

三层去重保证题目不重复：

| 层级 | 机制 | 说明 |
| --- | --- | --- |
| L1 题库去重 | 排除会话内 + 跨会话已完成题目 | 已完成 id 并集，见 `_get_all_done_exercise_ids` |
| L2 指纹硬去重 | 关键词集 MD5 指纹 | 命中历史指纹则提温重试（最多 3 次） |
| L3 Prompt 软去重 | 注入近期 10 条出题摘要 | 引导 LLM 主动避让雷同题 |

跨会话去重历史持久化在 `profiles/{domain_id}/exercise_history.json`，含 `generated_log`（生成记录）与 `done_exercises_all`（已完成集合）。

### 训练状态机

训练状态保存在画像的 `training_state` 字段，阶段流转如下：

```
IDLE → PRESENTING(R0) → SCAFFOLDING(R1-R5) → CONSOLIDATE → COMPLETE
```

- **PRESENTING**：首题呈现，用户首次作答。
- **SCAFFOLDING**：阶梯式引导，每轮揭示 1 条线索（R2 起按轮次对应线索索引），通过提问指向「未用上的信息」「推理断点」「相关概念」。
- **CONSOLIDATE**：复盘阶段，要求用户用自己的话重建完整推理框架，对照「分解-选择-组装-验证」模板。
- **COMPLETE**：训练完成，自动将题目标记为已完成并清理 `training_state`。

收敛条件（任一满足即进入 CONSOLIDATE）：`verdict == correct`、`converged == True`、或引导轮次达到上限 `MAX_LADDER_ROUND = 5`。状态推进由 LLM 回复末尾的 `training_meta` JSON 驱动（`advance_round`）。

### 线索隔离与答案隔离

为保证训练效度，系统实施双重隔离：

- **答案隔离**：参考答案（`reference_answer`）仅用于 LLM 出题时自检可解性与提炼线索，**永不注入训练引导 prompt**，也永不返回前端（`get_public_training_state` 与 `_build_exercise_response` 均剔除该字段）。判定依据完全基于「线索清单 + 题目本身 + 用户作答」。
- **线索隔离**：每轮仅揭示 1 条线索，禁止逐字输出尚未揭示的线索。`audit_reply_leak` 通过字符级 4-gram 重叠检测审计 LLM 回复，未揭示线索重叠率 ≥ 30% 即告警（`_LEAK_THRESHOLD`）。

### 多轮上下文

训练引导采用 multi-turn 上下文组装（`build_messages`）：最近 2 轮的「用户作答 + 导师引导」原文以对话历史形式注入，更早轮次转为轻量摘要（`history_digest`，仅含轮次/阶段/判定/缺失线索）。超阈值时复用 `context_engine` 触发上下文压缩，控制 LLM 调用成本。

### 自由知识点评估

训练前的可选评估环节复用 `SkillAssessor.generate_topic_assessment`，针对用户输入的任意自由文本知识点生成问卷。评估结果写入画像顶层 `topic_assessments` 数组（滑窗保留 10 条），**不污染 `skills.core` 固定技能分**，避免自由文本与固定 skill_id 强映射导致的语义错位。出题时通过 `get_topic_assessments_summary` 注入最近 5 条摘要，供 LLM 参考。

### 数据存储

| 数据 | 位置 | 说明 |
| --- | --- | --- |
| 训练状态机快照 | `profiles/{domain_id}/learning_profile.json` 的 `training_state` 字段 | 含当前题快照、轮次、阶段、recent_turns、history_digest |
| 跨会话去重历史 | `profiles/{domain_id}/exercise_history.json` | 生成记录与已完成题集合 |
| 自由知识点评估 | `profiles/{domain_id}/learning_profile.json` 的 `topic_assessments` 数组 | 滑窗 10 条 |
| 训练会话记录 | `sessions/{domain_id}/{date}/{time}_exercise-session.md` | 每轮作答与导师引导原文 |

## 添加新领域

1. 在 `domains/` 下新建文件夹，命名格式为 `{领域}_{主题}`，例如 `python_object_oriented_programming`。
2. 在该文件夹中创建 `skills.json`，定义核心技能、子技能、知识点分类、阶段与背景字段。
3. （可选）创建 `exercises/` 子目录，每道题一个 JSON 文件，字段包含 `exercise_id`、`title`、`stem`、`known_conditions`、`skill_ids`、`difficulty`、`reference_answer`、`clues`、`common_misconceptions`、`framework_template`。题库存在时训练出题优先命中题库。
4. 重启服务后即可在首页选择该领域开始学习或训练。

## 注意事项

- 生成新领域配置时 LLM 调用时间较长，已在 `src/domain_generator.py` 中单独延长至 180 秒超时。
- 训练出题（LLM 兜底）超时设为 120 秒，训练引导 SSE 流式保存等待上限 120 秒；路由层统一捕获 `httpx.HTTPError` 与 `asyncio.TimeoutError`，返回结构化错误而非 500。
- 修改 Python 源码后必须重启服务器进程（`main.py` 未启用 `reload=True`），新增端点才会生效；Jinja2 模板按请求读取，无需重启。
- 训练完成（COMPLETE）会自动清理 `training_state`；用户主动点「✕ 退出训练」调用 `/api/exercise/abandon` 清理状态，而 CONSOLIDATE 阶段的「结束训练」按钮保留状态以便后续恢复——二者语义不同。
- 会话记录、用户画像和知识总结分别保存在 `sessions/`、`profiles/` 和 `domains/{id}/` 中，建议定期备份。

## 版本信息

- **当前版本**：1.1.0
- v1.1.0：新增自适应习题训练子功能（双轨出题、三层去重、线索/答案隔离、状态机多轮收敛、断点恢复、自由知识点评估）；LLM 提供商扩展至 12 家。
- v1.0.0：支持领域管理、能力评估、个性化学习路线、苏格拉底式辅导、知识总结与上下文压缩。
