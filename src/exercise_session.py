"""
自适应习题训练核心模块

职责：
  - 题库双轨制：人工题库优先 + LLM 即时出题兜底
  - 三层去重：题库题排除 / LLM 指纹硬去重 / prompt 软去重
  - 训练状态机：IDLE → PRESENTING → SCAFFOLDING(R1-R5) → CONSOLIDATE → COMPLETE
  - Prompt 组装：训练 prompt 不注入 reference_answer（v1.1 答案隔离优化）

依赖复用：
  - LearningProfile._save_learning_progress 持久化 training_state
  - ResponseParser.extract_progress 解析训练 prompt 输出
  - LLMClient.chat / stream_chat
  - PromptLoader.load
"""
import asyncio
import datetime
import hashlib
import json
import logging
import re
from typing import Any, Dict, List, Optional

import httpx

from src.response_parser import ResponseParser

logger = logging.getLogger(__name__)


# ── 训练状态机常量 ──────────────────────────────────────────
PHASE_IDLE = "IDLE"
PHASE_PRESENTING = "PRESENTING"
PHASE_JUDGING = "JUDGING"
PHASE_SCAFFOLDING = "SCAFFOLDING"
PHASE_CONSOLIDATE = "CONSOLIDATE"
PHASE_COMPLETE = "COMPLETE"

# 收敛上限：连续引导达到 5 轮后强制进入复盘
MAX_LADDER_ROUND = 5

# LLM 出题重试上限（指纹硬去重失败时提温重试）
MAX_GENERATE_RETRY = 3

# 指纹算法：关键词最小长度
_FINGERPRINT_MIN_WORD_LEN = 2

# 指纹哈希截断长度
_FINGERPRINT_HASH_LEN = 16

# 软去重默认注入的历史条数
_RECENT_DIGEST_LIMIT = 10

# multi-turn 对话历史滑窗：保留最近 N 轮 user/assistant 原文，更早轮次转摘要
_RECENT_TURNS_LIMIT = 2

# 线索隔离审计：字符级 n-gram 大小（适合中文，4 字覆盖一个词组）
_LEAK_NGRAM_SIZE = 4

# 线索隔离审计：泄漏阈值（§12.2 要求未揭示线索 n-gram 重叠率 < 30%）
_LEAK_THRESHOLD = 0.30


class ExerciseSession:
    """自适应习题训练会话管理器

    一个实例对应一个领域（domain_id），状态挂载在 learning_profile.training_state，
    跨会话去重历史独立保存在 profiles/{domain_id}/exercise_history.json。
    """

    def __init__(
        self,
        llm_client,
        prompt_loader,
        domain_manager,
        learning_profile,
    ):
        self.llm_client = llm_client
        self.loader = prompt_loader
        self.dm = domain_manager
        self.profile = learning_profile

        # 跨会话去重历史文件：profiles/{domain_id}/exercise_history.json
        self.history_file = self.dm.profile_dir / "exercise_history.json"
        # 实例级历史缓存：避免单次出题流程内 6-7 次全量文件读写
        # 读写一致性：_load 命中缓存直接返回引用，_save 同步更新缓存 + 落盘
        self._history_cache: Optional[Dict[str, Any]] = None

        # Phase 3 注入点（默认未启用）
        self._knowledge_tracer = None

    def set_knowledge_tracer(self, tracer) -> None:
        """注入 Phase 3 知识追踪器（BKT/IRT）"""
        self._knowledge_tracer = tracer

    # ──────────────────────────────────────────────────────
    # 1. 题目指纹与硬去重
    # ──────────────────────────────────────────────────────

    def _fingerprint(self, stem: str) -> str:
        """题目指纹：关键词集 hash，规避细微文字差异绕过去重

        Args:
            stem: 题面文本

        Returns:
            16 位十六进制指纹串
        """
        if not stem:
            return "0" * _FINGERPRINT_HASH_LEN
        # 匹配长度 ≥ 2 的词（含中英文），去标点、统一小写、去重排序后 hash
        words = sorted(
            set(re.findall(rf"[\w\u4e00-\u9fff]{{{_FINGERPRINT_MIN_WORD_LEN},}}", stem.lower()))
        )
        digest = "|".join(words).encode("utf-8")
        return hashlib.md5(digest).hexdigest()[:_FINGERPRINT_HASH_LEN]

    def _is_duplicate(self, fp: str) -> bool:
        """硬去重检查：指纹是否已存在于跨会话生成历史

        Args:
            fp: 题目指纹

        Returns:
            True 表示重复
        """
        history = self._load_exercise_history()
        generated_fps = {
            item.get("fingerprint")
            for item in history.get("generated_log", [])
            if item.get("fingerprint")
        }
        return fp in generated_fps

    # ──────────────────────────────────────────────────────
    # 2. 跨会话去重历史持久化
    # ──────────────────────────────────────────────────────

    def _load_exercise_history(self) -> Dict[str, Any]:
        """加载跨会话去重历史（带实例级缓存）

        缓存策略：首次调用从文件加载并缓存到 self._history_cache；后续直接返回缓存。
        _save_exercise_history 会同步更新缓存，保证读写一致。
        注意：返回的是缓存引用，调用方就地修改即同步反映到缓存，
        _log_generated / _mark_exercise_done 依赖此行为（load → 改 → save）。

        Returns:
            {"generated_log": [...], "done_exercises_all": [...]}
        """
        if self._history_cache is not None:
            return self._history_cache
        if not self.history_file.exists():
            self._history_cache = {"generated_log": [], "done_exercises_all": []}
            return self._history_cache
        try:
            data = json.loads(self.history_file.read_text(encoding="utf-8"))
            data.setdefault("generated_log", [])
            data.setdefault("done_exercises_all", [])
        except (json.JSONDecodeError, OSError) as e:
            logger.warning(f"加载出题历史失败，使用空结构: {e}")
            data = {"generated_log": [], "done_exercises_all": []}
        self._history_cache = data
        return self._history_cache

    def _save_exercise_history(self, history: Dict[str, Any]) -> None:
        """保存跨会话去重历史（同步更新缓存 + 落盘）

        Args:
            history: 完整历史结构（通常为缓存引用，直接写盘）
        """
        self._history_cache = history  # 防御性赋值，保证缓存与落盘一致
        self.history_file.parent.mkdir(parents=True, exist_ok=True)
        self.history_file.write_text(
            json.dumps(history, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _log_generated(self, exercise: Dict[str, Any], fp: str) -> None:
        """记录一道 LLM 生成题到跨会话历史（不入题库文件）

        Args:
            exercise: LLM 生成的题目（含 stem/title/skill_ids 等）
            fp: 题目指纹
        """
        history = self._load_exercise_history()
        history.setdefault("generated_log", []).append(
            {
                "exercise_id": exercise.get("exercise_id", ""),
                "title": exercise.get("title", ""),
                "skill_ids": exercise.get("skill_ids", []),
                "fingerprint": fp,
                "stem_digest": (exercise.get("stem", "") or "")[:80],
                "created_at": datetime.datetime.now().isoformat(),
            }
        )
        # 同步累计到跨会话已完成集合
        done_all = set(history.get("done_exercises_all", []))
        if exercise.get("exercise_id"):
            done_all.add(exercise["exercise_id"])
        history["done_exercises_all"] = sorted(done_all)
        self._save_exercise_history(history)

    def _get_recent_generated_digest(self, limit: int = _RECENT_DIGEST_LIMIT) -> str:
        """获取近期已出题目摘要，注入出题 prompt 实现软去重

        Args:
            limit: 注入的最大历史条数

        Returns:
            可直接塞入 prompt 的多行字符串
        """
        history = self._load_exercise_history()
        recent = history.get("generated_log", [])[-limit:]
        if not recent:
            return "（暂无历史题目）"
        lines = [
            f"- {item.get('title', '无题')}（{item.get('skill_ids', [])}）"
            for item in recent
        ]
        return "近期已出过以下题目，请避免重复或雷同：\n" + "\n".join(lines)

    # ──────────────────────────────────────────────────────
    # 3. 人工题库加载
    # ──────────────────────────────────────────────────────

    def _load_exercises_for_skills(self, skill_ids: List[str]) -> List[Dict[str, Any]]:
        """加载题库中匹配指定技能的题目（题库空或目录不存在时返回 []）

        Args:
            skill_ids: 目标技能 id 列表

        Returns:
            匹配的题目列表（保持文件名排序，便于可复现）
        """
        ex_dir = self.dm.domain_dir / "exercises"
        if not ex_dir.exists():
            return []

        target_skills = set(skill_ids or [])
        exercises: List[Dict[str, Any]] = []
        for f in sorted(ex_dir.glob("*.json")):
            try:
                ex = json.loads(f.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError) as e:
                logger.warning(f"加载题目失败 {f.name}: {e}")
                continue
            # skill_ids 为空时不做技能过滤（兜底全部可用）
            if target_skills and not (set(ex.get("skill_ids", [])) & target_skills):
                continue
            exercises.append(ex)
        return exercises

    # ──────────────────────────────────────────────────────
    # 4. 辅助：知识体系摘要（出题 prompt 注入用）
    # ──────────────────────────────────────────────────────

    @staticmethod
    def _build_knowledge_summary(skills_config: Dict[str, Any]) -> str:
        """从 skills_config 提炼知识体系摘要，供 LLM 出题参考

        Args:
            skills_config: DomainManager.skills_config

        Returns:
            多行文本摘要
        """
        lines: List[str] = []
        tree = skills_config.get("skill_tree", {})

        core_skills = tree.get("core_skills", [])
        if core_skills:
            lines.append("核心技能：")
            for s in core_skills:
                lines.append(f"  - {s.get('id')}（{s.get('name')}）")

        for group in tree.get("sub_skill_groups", []):
            cat = group.get("category_name", "")
            skills = [s.get("name", s.get("id", "")) for s in group.get("skills", [])]
            lines.append(f"{cat}: {', '.join(skills)}")

        return "\n".join(lines) if lines else "（未配置知识体系）"

    # ──────────────────────────────────────────────────────
    # 占位：后续步骤实现的方法（保持类接口完整，便于渐进式开发）
    # ──────────────────────────────────────────────────────

    async def generate_exercise(
        self,
        skill_ids: List[str],
        topic_focus: Optional[str] = None,
    ) -> Dict[str, Any]:
        """LLM 即时出题（题库无匹配题时兜底）

        三层去重中的 L2（指纹硬去重）+ L3（prompt 软去重）在此实现：
          - L3：将近期生成摘要注入出题 prompt
          - L2：指纹命中历史则提温重试，最多 MAX_GENERATE_RETRY 次

        Args:
            skill_ids: 目标技能 id 列表
            topic_focus: 用户输入的训练焦点（自由文本），注入出题 prompt

        Returns:
            合规的题目字典（含 reference_answer，仅存档用，不进入 training prompt）

        Raises:
            ValueError: 重试上限仍失败
        """
        # 概念性焦点（含"定义/区别/原理"等关键词）走概念辨析题模板，其余走应用题模板
        template_name = (
            "exercise_generation_concept"
            if self._is_conceptual_focus(topic_focus)
            else "exercise_generation"
        )
        prompt = self.loader.load(
            template_name,
            self._build_generation_variables(skill_ids, topic_focus=topic_focus),
        )
        messages = [
            {"role": "system", "content": "你是习题设计师。严格输出合法 JSON，不要任何其他文字。"},
            {"role": "user", "content": prompt},
        ]

        last_error = "未知错误"
        for attempt in range(MAX_GENERATE_RETRY):
            temperature = 0.7 if attempt == 0 else 0.9  # 重试提温
            try:
                # 出题为复杂 JSON 生成，60s 偏短（参考 domain_generator 180s），
                # 取 120s 折中：既给 LLM 足够时间，又避免用户过长等待
                raw = await self.llm_client.chat(messages, temperature=temperature, timeout=120)
            except (ValueError, RuntimeError, httpx.HTTPError, asyncio.TimeoutError) as e:
                # httpx.HTTPError 涵盖 ReadTimeout/ConnectTimeout/NetworkError 等
                # 注意：httpx.ReadTimeout 不继承 Python 内置 TimeoutError，必须显式捕获 httpx.HTTPError
                last_error = f"LLM 调用失败: {type(e).__name__}: {e}"
                logger.warning(f"出题 LLM 调用失败 (attempt={attempt}): {type(e).__name__}: {e}")
                continue

            ex = ResponseParser.extract_json_from_response(raw)
            if not ex or not self._validate_generated_exercise(ex):
                last_error = "LLM 出题格式无效"
                logger.warning(f"出题格式校验失败 (attempt={attempt}): {raw[:200]}")
                continue

            fp = self._fingerprint(ex.get("stem", ""))
            if not self._is_duplicate(fp):
                ex["exercise_id"] = f"gen_{datetime.datetime.now().strftime('%Y%m%d%H%M%S')}"
                ex["generated"] = True
                self._log_generated(ex, fp)
                logger.info(f"LLM 出题成功 | id={ex['exercise_id']} | fp={fp}")
                return ex

            last_error = "指纹重复"
            logger.info(f"出题指纹重复 (attempt={attempt}), 提温重试")

        raise ValueError(f"LLM 出题失败（重试 {MAX_GENERATE_RETRY} 次）: {last_error}")

    # 概念性焦点关键词：命中任一则走概念辨析题模板
    # 注：不含"特征"（易与"特征工程"歧义）、"分类"（易与"分类算法/任务"歧义）
    _CONCEPTUAL_KEYWORDS = (
        "定义", "区别", "概念", "原理", "辨析", "区分", "异同",
        "含义", "本质", "是什么", "什么是", "理解为", "有何不同",
    )

    @classmethod
    def _is_conceptual_focus(cls, topic_focus: Optional[str]) -> bool:
        """判断训练焦点是否为概念性（需出概念辨析题而非业务应用题）

        Args:
            topic_focus: 用户输入的训练焦点（自由文本）

        Returns:
            True 表示焦点含概念性关键词，应走 exercise_generation_concept 模板；
            None/空字符串/非概念性焦点返回 False，走默认应用题模板。
        """
        if not topic_focus or not topic_focus.strip():
            return False
        text = topic_focus.strip()
        return any(kw in text for kw in cls._CONCEPTUAL_KEYWORDS)

    def _validate_generated_exercise(self, ex: Dict[str, Any]) -> bool:
        """校验 LLM 出题格式合规性

        必填字段：title/stem/reference_answer（非空字符串）、skill_ids（非空列表）、
        known_conditions（列表）、clues（非空列表）、difficulty（0.0-1.0 数值）
        """
        if not isinstance(ex, dict):
            return False
        for field in ("title", "stem", "reference_answer"):
            value = ex.get(field)
            if not isinstance(value, str) or not value.strip():
                return False
        if not isinstance(ex.get("skill_ids"), list) or not ex.get("skill_ids"):
            return False
        if not isinstance(ex.get("known_conditions"), list):
            return False
        if not isinstance(ex.get("clues"), list) or not ex.get("clues"):
            return False
        difficulty = ex.get("difficulty")
        if not isinstance(difficulty, (int, float)) or not (0.0 <= difficulty <= 1.0):
            return False
        return True

    def _build_generation_variables(
        self,
        skill_ids: List[str],
        topic_focus: Optional[str] = None,
    ) -> Dict[str, str]:
        """组装出题 prompt 的模板变量"""
        weak = self.profile.get_weak_areas() or list(skill_ids or [])
        skills_config = self.dm.skills_config
        weak_text = ", ".join(weak) if weak else "无明确薄弱点，请随机选一个核心技能"
        return {
            "domain_name": skills_config.get("domain_name", ""),
            "knowledge_hierarchy": self._build_knowledge_summary(skills_config),
            "weak_skills": weak_text,
            "user_phase": self.profile.learning_progress.get("user", {}).get("phase", "完全新手"),
            "skill_scores_summary": self.profile.get_skill_scores_summary(),
            "recent_generated_digest": self._get_recent_generated_digest(),
            "topic_focus": topic_focus or "（用户未指定训练焦点，请基于薄弱环节出题）",
            "topic_assessments_summary": self.profile.get_topic_assessments_summary(),
        }

    async def pick_exercise(
        self,
        skill_ids: Optional[List[str]] = None,
        topic_focus: Optional[str] = None,
    ) -> Dict[str, Any]:
        """双轨选题：题库优先 → LLM 兜底；含三层去重

        Args:
            skill_ids: 可选目标技能；缺省时用薄弱点，再缺省取核心技能顺序
            topic_focus: 用户输入的训练焦点（自由文本），透传给 LLM 兜底出题

        Returns:
            题目字典（题库题或 LLM 生成题）
        """
        target_skills = (
            list(skill_ids) if skill_ids
            else self.profile.get_weak_areas()
            or self._get_default_skill_ids()
        )

        # L1 题库去重：排除会话内 + 跨会话已完成的题
        candidates = self._load_exercises_for_skills(target_skills)
        done = self._get_all_done_exercise_ids()
        available = [ex for ex in candidates if ex.get("exercise_id") not in done]

        if available:
            logger.info(f"题库选题命中 | 候选 {len(candidates)} 可用 {len(available)}")
            return available[0]

        # 题库无匹配 → LLM 兜底（透传 topic_focus 让 LLM 围绕焦点出题）
        logger.info("题库无匹配题，转 LLM 即时出题")
        return await self.generate_exercise(target_skills, topic_focus=topic_focus)

    def _get_all_done_exercise_ids(self) -> set:
        """会话内 + 跨会话已完成题目 id 的并集"""
        ts = self.get_training_state()
        done_session = set(ts.get("done_exercises", []))
        history = self._load_exercise_history()
        done_all = set(history.get("done_exercises_all", []))
        return done_session | done_all

    def _get_default_skill_ids(self) -> List[str]:
        """无薄弱点时的兜底技能顺序（取核心技能 id 列表）"""
        tree = self.dm.skills_config.get("skill_tree", {})
        return [s["id"] for s in tree.get("core_skills", []) if s.get("id")]

    def build_messages(self, user_answer: str) -> List[Dict[str, str]]:
        """组装训练 messages = [system + 最近 N 轮原文 + 当前轮训练 prompt]

        multi-turn 上下文：最近 _RECENT_TURNS_LIMIT 轮的 {user_answer, assistant_reply}
        原文以 multi-turn 形式注入；更早轮次仍走 history_digest 文本摘要。
        首轮（recent_turns 为空）退化为 [system, user]，与历史行为一致。

        v1.1 答案隔离：不注入 reference_answer，仅注入 stem/clues/common_misconceptions
        及训练状态变量。clues 本身是从参考答案提炼的关键步骤，足以作为判定锚点。

        Args:
            user_answer: 用户本轮作答文本

        Returns:
            OpenAI 兼容的 messages 列表

        Raises:
            ValueError: 无训练状态时
        """
        ts = self.get_training_state()
        if not ts:
            raise ValueError("无训练状态，无法组装训练 messages")

        snapshot = ts.get("current_exercise_snapshot", {}) or {}
        recent_turns = ts.get("recent_turns", [])  # 旧 profile 兜底

        messages: List[Dict[str, str]] = [
            {
                "role": "system",
                "content": "你是思维训练导师，严格遵循苏格拉底式引导，回复末尾必须输出合法 JSON 代码块。",
            },
        ]

        # 展开最近 N 轮原文为 user/assistant 对
        for entry in recent_turns[-_RECENT_TURNS_LIMIT:]:
            rnd = entry.get("round", "?")
            phase = entry.get("phase", PHASE_SCAFFOLDING)
            ua = entry.get("user_answer", "") or "（用户未作答）"
            messages.append({
                "role": "user",
                "content": f"[R{rnd}|{phase}] {ua}",
            })
            # 历史 assistant：剥离 JSON 代码块 + 附加判定摘要行
            teaching = self._strip_json_block(entry.get("assistant_reply", ""))
            verdict_line = (
                f"\n[本轮判定: {entry.get('verdict', '?')} | "
                f"缺失线索: {entry.get('missing_clues', [])} | "
                f"缺失概念: {entry.get('missing_concepts', [])}]"
            )
            messages.append({"role": "assistant", "content": teaching + verdict_line})

        # 当前轮 user prompt（history_digest 字段现仅含早于 recent_turns 的轮次摘要）
        prompt = self.loader.load(
            "exercise_training",
            self._build_training_variables(snapshot, ts, user_answer),
        )
        messages.append({"role": "user", "content": prompt})
        return messages

    def _build_training_variables(
        self,
        snapshot: Dict[str, Any],
        ts: Dict[str, Any],
        user_answer: str,
    ) -> Dict[str, str]:
        """组装训练 prompt 的模板变量（不含 reference_answer）"""
        skills_config = self.dm.skills_config
        weak = self.profile.get_weak_areas()
        return {
            "domain_name": skills_config.get("domain_name", ""),
            "stem": snapshot.get("stem", ""),
            "known_conditions": self._format_list(snapshot.get("known_conditions")),
            "clues": self._format_enumerated_list(snapshot.get("clues")),
            "common_misconceptions": self._format_list(snapshot.get("common_misconceptions")),
            "skill_scores_summary": self.profile.get_skill_scores_summary(),
            "weak_areas": ", ".join(weak) if weak else "无明确薄弱点",
            "framework_template": snapshot.get("framework_template", "分解-选择-组装-验证"),
            "ladder_round": str(ts.get("round", 0)),
            "training_phase": ts.get("phase", "PRESENTING"),
            "user_answer": user_answer or "（用户未作答）",
            "history_digest": self._format_history_digest(ts.get("history_digest", [])),
            "core_skills_json": self._build_core_skills_json(),
            "phase_label": self.profile.learning_progress.get("user", {}).get("phase", "完全新手"),
            "topic_focus": ts.get("topic_focus") or "（无明确焦点）",
        }

    @staticmethod
    def _format_list(items: Any) -> str:
        """普通列表 → 多行文本（空列表返回占位符）"""
        if not items:
            return "（无）"
        return "\n".join(str(item) for item in items)

    @staticmethod
    def _format_enumerated_list(items: Any) -> str:
        """线索清单 → 带序号的多行文本（揭示顺序）"""
        if not items:
            return "（无线索）"
        return "\n".join(f"{i}. {item}" for i, item in enumerate(items))

    @staticmethod
    def _format_history_digest(history_digest: List[Dict[str, Any]]) -> str:
        """历史轮次摘要 → 可读文本（含 phase 标注，区分同 round 不同阶段）"""
        if not history_digest:
            return "（首轮，暂无历史）"
        lines = []
        for item in history_digest:
            rnd = item.get("round", "?")
            phase = item.get("phase", PHASE_SCAFFOLDING)
            verdict = item.get("verdict", "?")
            missing = item.get("missing_clues", [])
            lines.append(f"R{rnd}|{phase}: {verdict} | 缺失线索: {missing}")
        return "\n".join(lines)

    @staticmethod
    def _strip_json_block(reply: str) -> str:
        """剥离末尾 ```json ... ``` 代码块，保留教学正文

        用于 multi-turn 历史中的 assistant 消息：移除 JSON 结构（含 scores 等
        内部字段），仅保留教学内容供 LLM 承接引导脉络。

        Args:
            reply: LLM 完整回复（教学正文 + JSON 代码块）

        Returns:
            剥离 JSON 后的教学正文；剥离失败兜底返回原文
        """
        if not reply:
            return ""
        pattern = r"```(?:json)?\s*\{[\s\S]*?\}\s*```"
        cleaned = re.sub(pattern, "", reply).strip()
        return cleaned or reply

    def _build_core_skills_json(self) -> str:
        """构造 scores 对象的核心技能键模板（供 LLM 填评分）"""
        tree = self.dm.skills_config.get("skill_tree", {})
        skills = [s["id"] for s in tree.get("core_skills", []) if s.get("id")]
        if not skills:
            return ""
        return "\n".join(f'      "{sid}": 0' for sid in skills)

    async def start_training(
        self,
        skill_ids: Optional[List[str]] = None,
        topic_focus: Optional[str] = None,
    ) -> Dict[str, Any]:
        """开始训练：选题 + 初始化 training_state + 返回题面

        Args:
            skill_ids: 可选目标技能
            topic_focus: 用户输入的训练焦点（自由文本），透传给出题 + 挂到 training_state

        Returns:
            题面响应字典（不含 reference_answer，答案隔离）
        """
        exercise = await self.pick_exercise(skill_ids, topic_focus=topic_focus)
        self._init_training_state(exercise)
        # 把 topic_focus 挂到 training_state，供训练 prompt 感知本次焦点
        if topic_focus:
            ts = self.get_training_state()
            if ts:
                ts["topic_focus"] = topic_focus
                self.profile._save_learning_progress()
        logger.info(
            f"训练开始 | exercise_id={exercise.get('exercise_id')} "
            f"| generated={exercise.get('generated', False)} "
            f"| topic_focus={topic_focus or '无'}"
        )
        return self._build_exercise_response(exercise)

    async def next_exercise(self) -> Dict[str, Any]:
        """下一题：重新选题 + 初始化新状态（当前题若未完成将被覆盖）"""
        return await self.start_training()

    def _build_exercise_response(self, exercise: Dict[str, Any]) -> Dict[str, Any]:
        """构造对外的题面响应（剔除 reference_answer，答案隔离铁律）

        Args:
            exercise: 题目全量字典

        Returns:
            API 响应字典，绝不包含 reference_answer 字段
        """
        return {
            "success": True,
            "exercise_id": exercise.get("exercise_id", ""),
            "title": exercise.get("title", ""),
            "stem": exercise.get("stem", ""),
            "known_conditions": exercise.get("known_conditions", []),
            "skill_ids": exercise.get("skill_ids", []),
            "difficulty": exercise.get("difficulty", 0.5),
            "generated": exercise.get("generated", False),
            "assessment_recommended": self.is_assessment_recommended(),
            "phase": PHASE_PRESENTING,
            "round": 0,
        }

    # ──────────────────────────────────────────────────────
    # 5. 训练状态机
    # ──────────────────────────────────────────────────────

    def _init_training_state(self, exercise: Dict[str, Any]) -> Dict[str, Any]:
        """初始化训练状态机快照并持久化

        Args:
            exercise: 题目全量字典（含 reference_answer，用于 LLM 生成题状态恢复）

        Returns:
            初始化后的 training_state
        """
        now = datetime.datetime.now().isoformat()
        ts = {
            "current_exercise_id": exercise.get("exercise_id", ""),
            "current_exercise_snapshot": exercise,
            "round": 0,
            "phase": PHASE_PRESENTING,
            "history_digest": [],
            "recent_turns": [],
            "done_exercises": [],
            "started_at": now,
            "last_trained_at": now,
        }
        self.profile.learning_progress["training_state"] = ts
        self.profile._save_learning_progress()
        return ts

    def get_training_state(self) -> Dict[str, Any]:
        """读取当前训练状态机快照（无训练时返回空 dict）"""
        return self.profile.learning_progress.get("training_state", {}) or {}

    def get_public_training_state(self) -> Dict[str, Any]:
        """返回剔除 reference_answer 的状态快照（供 API/前端使用，答案隔离铁律）

        额外清洗 recent_turns 里 assistant_reply 的 JSON 代码块：
        scores 等内部字段不暴露给前端，仅保留教学内容。
        返回 public 副本，不污染内部 training_state。
        """
        ts = self.get_training_state()
        if not ts:
            return {}
        snapshot = dict(ts)
        ex = dict(ts.get("current_exercise_snapshot", {}) or {})
        ex.pop("reference_answer", None)
        snapshot["current_exercise_snapshot"] = ex

        # deep copy recent_turns，剥离 assistant_reply 的 JSON 块
        recent = ts.get("recent_turns", [])
        cleaned_recent = []
        for entry in recent:
            cleaned = dict(entry)
            cleaned["assistant_reply"] = self._strip_json_block(
                entry.get("assistant_reply", "")
            )
            cleaned_recent.append(cleaned)
        snapshot["recent_turns"] = cleaned_recent
        return snapshot

    def advance_round(
        self,
        training_meta: Dict[str, Any],
        user_answer: str = "",
        assistant_reply: str = "",
    ) -> Dict[str, Any]:
        """根据 LLM 返回的 training_meta 推进状态机

        收敛条件（任一满足即进入 CONSOLIDATE）：
          - verdict == 'correct'
          - converged == True
          - round >= MAX_LADDER_ROUND (5)

        CONSOLIDATE 阶段再次判定为通过时 → COMPLETE，并记录已完成题。

        multi-turn 上下文：本轮 entry（含 user_answer/assistant_reply 原文）追加到
        recent_turns；超 _RECENT_TURNS_LIMIT 时弹出最旧条目，将其轻量字段
        （round/phase/verdict/missing_clues/missing_concepts）转入 history_digest。

        Args:
            training_meta: LLM 输出的训练元数据
            user_answer: 用户本轮作答原文（用于 multi-turn 历史）
            assistant_reply: LLM 本轮回复全文（含 JSON 代码块）

        Returns:
            推进后的 training_state
        """
        ts = self.get_training_state()
        if not ts:
            logger.warning("advance_round 在无训练状态时被调用，忽略")
            return {}

        verdict = training_meta.get("verdict", "wrong")
        converged = bool(training_meta.get("converged", False))
        current_phase = ts.get("phase", PHASE_PRESENTING)
        current_round = ts.get("round", 0)

        # 构造本轮完整 entry（推进前快照）
        entry = {
            "round": current_round,
            "phase": current_phase,
            "verdict": verdict,
            "user_answer": user_answer,
            "assistant_reply": assistant_reply,
            "missing_clues": training_meta.get("missing_clues", []),
            "missing_concepts": training_meta.get("missing_concepts", []),
        }

        # 滑窗：追加到 recent_turns，超限则弹出最旧到 history_digest（仅轻量字段）
        recent = ts.setdefault("recent_turns", [])
        recent.append(entry)
        if len(recent) > _RECENT_TURNS_LIMIT:
            overflowed = recent.pop(0)
            ts.setdefault("history_digest", []).append(
                {
                    "round": overflowed["round"],
                    "phase": overflowed.get("phase", PHASE_SCAFFOLDING),
                    "verdict": overflowed["verdict"],
                    "missing_clues": overflowed["missing_clues"],
                    "missing_concepts": overflowed["missing_concepts"],
                }
            )

        if current_phase == PHASE_CONSOLIDATE:
            # 复盘阶段：通过即完成，否则继续复盘
            if verdict == "correct" or converged:
                ts["phase"] = PHASE_COMPLETE
                self._mark_exercise_done(ts)
                # 训练完成：自动清理 training_state（已完成题已入 exercise_history.json）
                # 提前 return，跳过末尾冗余 _save（clear_training_state 内部已 _save）
                self.clear_training_state()
                logger.info(
                    f"训练完成，已清理 training_state | "
                    f"exercise_id={ts.get('current_exercise_id')}"
                )
                return ts
            # 复盘未通过：保持 CONSOLIDATE，不递增 round
        elif self._is_converged(verdict, converged, current_round):
            ts["phase"] = PHASE_CONSOLIDATE
        else:
            ts["round"] = current_round + 1
            ts["phase"] = PHASE_SCAFFOLDING

        ts["last_trained_at"] = datetime.datetime.now().isoformat()
        self.profile._save_learning_progress()
        return ts

    @staticmethod
    def _is_converged(verdict: str, converged: bool, current_round: int) -> bool:
        """判断是否满足收敛条件（进入复盘）"""
        if verdict == "correct" or converged:
            return True
        return current_round >= MAX_LADDER_ROUND

    # ──────────────────────────────────────────────────────
    # 6. 线索隔离审计（§12.2 验收）
    # ──────────────────────────────────────────────────────

    def audit_reply_leak(self, reply: str) -> Dict[str, Any]:
        """对 LLM 回复做线索隔离审计（公开入口，供 API 路由调用）

        自动从 training_state 读取当前题的 clues 与 round，
        仅审计"尚未揭示"的线索。

        Args:
            reply: LLM 回复全文

        Returns:
            审计结果字典，结构同 _audit_leak
        """
        ts = self.get_training_state()
        if not ts:
            return {"leaked_indices": [], "max_overlap": 0.0, "details": []}
        snapshot = ts.get("current_exercise_snapshot", {}) or {}
        clues = snapshot.get("clues", []) or []
        if not clues:
            return {"leaked_indices": [], "max_overlap": 0.0, "details": []}
        current_round = ts.get("round", 0)
        return self._audit_leak(reply, clues, current_round)

    def _audit_leak(
        self,
        reply: str,
        clues: List[str],
        current_round: int = 0,
    ) -> Dict[str, Any]:
        """线索隔离审计：检测 LLM 回复是否逐字泄漏尚未揭示的线索

        使用字符级 n-gram 重叠检测。已揭示线索数 = max(0, round - 1)
        （R0/R1 无线索揭示，R2 揭示第 1 条，R3 揭示第 2 条…）。
        阈值：重叠率 ≥ 30% 视为泄漏（§12.2）。

        Args:
            reply: LLM 回复全文
            clues: 本题全部线索列表（按揭示顺序排列）
            current_round: 当前引导轮次（默认 0）

        Returns:
            {"leaked_indices": [...], "max_overlap": float, "details": [...]}
        """
        revealed_count = max(0, current_round - 1)
        unrevealed = clues[revealed_count:] if revealed_count < len(clues) else []

        if not unrevealed:
            return {"leaked_indices": [], "max_overlap": 0.0, "details": []}

        reply_ngrams = self._extract_ngrams(reply, _LEAK_NGRAM_SIZE)

        details: List[Dict[str, Any]] = []
        leaked_indices: List[int] = []
        max_overlap = 0.0

        for offset, clue in enumerate(unrevealed):
            clue_ngrams = self._extract_ngrams(clue, _LEAK_NGRAM_SIZE)
            if not clue_ngrams:
                continue
            overlap = len(reply_ngrams & clue_ngrams) / len(clue_ngrams)
            actual_index = revealed_count + offset

            details.append({
                "clue_index": actual_index,
                "overlap": round(overlap, 4),
                "leaked": overlap >= _LEAK_THRESHOLD,
            })
            if overlap >= _LEAK_THRESHOLD:
                leaked_indices.append(actual_index)
            if overlap > max_overlap:
                max_overlap = overlap

        if leaked_indices:
            logger.warning(
                "线索隔离审计告警 | 泄漏线索索引=%s | 最大重叠率=%.2f%% | 阈值=%.0f%%",
                leaked_indices,
                max_overlap * 100,
                _LEAK_THRESHOLD * 100,
            )

        return {
            "leaked_indices": leaked_indices,
            "max_overlap": round(max_overlap, 4),
            "details": details,
        }

    @staticmethod
    def _extract_ngrams(text: str, n: int) -> set:
        """提取字符级 n-gram 集合（去除所有空白后切分）

        适合中文文本：4-gram 约覆盖一个词组粒度。
        """
        cleaned = re.sub(r"\s+", "", text).lower()
        if len(cleaned) < n:
            return {cleaned} if cleaned else set()
        return {cleaned[i : i + n] for i in range(len(cleaned) - n + 1)}

    def _mark_exercise_done(self, ts: Dict[str, Any]) -> None:
        """将当前题标记为已完成（会话内 + 跨会话）"""
        ex_id = ts.get("current_exercise_id", "")
        if not ex_id:
            return
        done = ts.setdefault("done_exercises", [])
        if ex_id not in done:
            done.append(ex_id)

        # 同步跨会话已完成集合
        history = self._load_exercise_history()
        done_all = set(history.get("done_exercises_all", []))
        done_all.add(ex_id)
        history["done_exercises_all"] = sorted(done_all)
        self._save_exercise_history(history)

    def clear_training_state(self) -> None:
        """清理训练状态（退出训练时调用）"""
        if "training_state" in self.profile.learning_progress:
            del self.profile.learning_progress["training_state"]
            self.profile._save_learning_progress()

    # ──────────────────────────────────────────────────────
    # 6. 评估建议（§1.3 入口前置）
    # ──────────────────────────────────────────────────────

    def is_assessment_recommended(self) -> bool:
        """判断是否建议先做入门评估（画像技能分全 0 时为 True）"""
        core = self.profile.learning_progress.get("skills", {}).get("core", {})
        if not core:
            return True
        return all(score == 0 for score in core.values())
