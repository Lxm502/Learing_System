"""
系统提示词管理模块

职责：
  1. 领域创建时预生成基础 system prompt（知识体系固定，一次写入）
  2. 每次 LLM 响应后异步更新用户画像段落
  3. 请求时直接读取最新 prompt，零组装开销

文件结构：
  prompts/
    {domain_id}_system.md    ← 每个领域一个独立 system prompt 文件
"""

import json
import logging
import re
from pathlib import Path
from typing import Dict, Optional

logger = logging.getLogger(__name__)


class SystemPromptManager:
    """系统提示词管理器：预生成 + 异步更新"""

    def __init__(self, base_dir: Path, config_manager=None):
        self.base_dir = base_dir
        self.prompts_dir = base_dir / 'prompts'
        self.config_manager = config_manager

    def _prompt_path(self, domain_id: str) -> Path:
        """获取领域对应的 system prompt 文件路径"""
        return self.prompts_dir / f'{domain_id}_system.md'

    # ── 领域创建时 ──────────────────────────────────────

    def create_base_prompt(
        self,
        domain_id: str,
        skills_config: Dict,
        learning_progress: Optional[Dict] = None,
    ) -> Path:
        """在领域创建时生成基础 system prompt 文件。

        知识体系在此处展开并写入文件，后续不再变更。
        文件包含五段：
          1. 角色定义（从模板提取）
          2. 完整知识体系（从 skills_config 展开）
          3. 用户当前状态（初始占位）
          4. 学习过程（初始为空）
          5. 输出格式要求（从模板提取）

        Args:
            domain_id: 领域 ID
            skills_config: 领域技能配置（skills.json 内容）
            learning_progress: 学习进度数据（可选，用于恢复已有记录）

        Returns:
            生成的 prompt 文件路径
        """
        prompt_path = self._prompt_path(domain_id)
        template = self._load_template()

        # 1. 从模板提取角色定义部分
        role_section = self._extract_role_section(template)

        # 2. 从模板提取输出格式部分
        format_section = self._extract_format_section(template)

        # 3. 展开知识体系（固定部分）
        knowledge_section = self._build_knowledge_section(skills_config)

        # 4. 初始用户画像（占位，后续异步更新）
        user_section = self._build_user_context_section({}, skills_config)

        # 5. 学习过程段落
        lp = learning_progress or {}
        learning_body = self._build_learning_process_section(lp.get('learning_records', []))

        # 6. 组装
        content = (
            f"# 角色定义\n{role_section}\n\n"
            f"---\n\n"
            f"# 知识体系\n{knowledge_section}\n\n"
            f"---\n\n"
            f"# 用户当前状态\n{user_section}\n\n"
            f"---\n\n"
            f"## 学习过程\n{learning_body}\n\n"
            f"---\n\n"
            f"# 输出要求\n{format_section}\n"
        )

        prompt_path.parent.mkdir(parents=True, exist_ok=True)
        prompt_path.write_text(content, encoding='utf-8')
        logger.info(
            f"已生成基础 system prompt: {prompt_path.name} ({len(content)} chars)"
        )

        return prompt_path

    # ── 每次 LLM 响应后（异步） ────────────────────────

    def update_user_context(
        self,
        domain_id: str,
        learning_progress: Dict,
        skills_config: Dict,
    ) -> Path:
        """异步更新 system prompt 中的用户画像和学习过程段落。

        在每次 LLM 响应 + LearningProfile 更新后调用。
        替换 prompt 文件中的 # 用户当前状态 和 ## 学习过程 两个段落。

        Args:
            domain_id: 领域 ID
            learning_progress: 更新后的学习进度数据（含 learning_records）
            skills_config: 领域技能配置

        Returns:
            更新后的 prompt 文件路径
        """
        prompt_path = self._prompt_path(domain_id)
        if not prompt_path.exists():
            return self.create_base_prompt(
                domain_id, skills_config,
                learning_progress=learning_progress,
            )

        # 读取现有 prompt
        content = prompt_path.read_text(encoding='utf-8')

        # 1. 替换 # 用户当前状态 段落
        new_user_section = self._build_user_context_section(
            learning_progress, skills_config,
        )
        content = self._replace_section(content, '# 用户当前状态', new_user_section)

        # 2. 替换 ## 学习过程 段落
        raw_records = learning_progress.get('learning_records', [])
        new_learning_body = self._build_learning_process_section(raw_records)
        content = self._replace_section(content, '## 学习过程', new_learning_body)

        prompt_path.write_text(content, encoding='utf-8')
        logger.debug(f"已更新用户画像和学习过程: {prompt_path.name}")

        return prompt_path

    # ── 请求时 ─────────────────────────────────────────

    def load_prompt(self, domain_id: str) -> str:
        """加载领域对应的 system prompt（直接读文件）。

        这是请求路径上的核心方法 — O(1) 读取，零组装开销。
        如果文件不存在，返回空字符串，由调用方回退到旧版 PromptBuilder。

        Args:
            domain_id: 领域 ID

        Returns:
            system prompt 文本
        """
        prompt_path = self._prompt_path(domain_id)
        if prompt_path.exists():
            return prompt_path.read_text(encoding='utf-8')

        logger.warning(f"未找到预生成 prompt: {prompt_path.name}，回退到实时组装")
        return ""

    def delete_prompt(self, domain_id: str) -> bool:
        """删除领域对应的 system prompt 文件"""
        prompt_path = self._prompt_path(domain_id)
        if prompt_path.exists():
            prompt_path.unlink()
            logger.info(f"已删除 prompt: {prompt_path.name}")
            return True
        return False

    # ── 内部方法 ───────────────────────────────────────

    def _load_template(self) -> str:
        """加载 system prompt 模板"""
        default = self.base_dir / 'prompts' / 'system_prompt.txt'
        if default.exists():
            return default.read_text(encoding='utf-8')
        return ""

    def _extract_role_section(self, template: str) -> str:
        """从模板中提取角色定义部分"""
        # 取到第一个 # 知识体系 / ## 知识体系 / 知识体系 之前的内容
        match = re.search(
            r'^(.*?)(?=#\s*知识体系|知识体系)',
            template,
            re.DOTALL,
        )
        if match:
            return match.group(1).strip()
        return template[:500]  # 兜底

    def _extract_format_section(self, template: str) -> str:
        """从模板中提取输出格式部分"""
        match = re.search(r'(结构化输出要求.*)', template, re.DOTALL)
        if match:
            return match.group(1).strip()
        return ""

    def _build_knowledge_section(self, skills_config: Dict) -> str:
        """基于 skills_config 展开知识体系（纯文本，无变量）"""
        domain_name = skills_config.get('domain_name', '本领域')
        lines = [
            f"你是一位资深的{domain_name}导师，专注于帮助用户学习。",
            "",
        ]

        # 苏格拉底教学法（固定段落）
        lines.extend([
            "## 苏格拉底教学法（必须执行）",
            "- 禁止直接给答案",
            "- 先问用户理解",
            "- 引导思考",
            "- 逐步逼近答案",
            "- 控制节奏",
            "",
        ])

        # 知识体系
        categories = skills_config.get('knowledge_system', {}).get('categories', [])
        if categories:
            lines.append("## 知识体系（覆盖范围一览）")
            for cat in categories:
                lines.append(f"\n### {cat['name']}")
                for skill in cat.get('skills', []):
                    lines.append(f"- {skill}")

        # 兼容旧版 skill_tree 结构
        skill_tree = skills_config.get('skill_tree', {})
        if not categories and skill_tree:
            core_skills = skill_tree.get('core_skills', [])
            if core_skills:
                lines.append("\n## 核心技能")
                for s in core_skills:
                    lines.append(f"- {s.get('name', '')}")

            groups = skill_tree.get('sub_skill_groups', [])
            if groups:
                lines.append("\n## 知识点")
                for group in groups:
                    lines.append(f"\n### {group.get('category_name', '')}")
                    for s in group.get('skills', []):
                        lines.append(f"- {s.get('name', '')}")

        return '\n'.join(lines)

    def _replace_section(self, content: str, section_title: str, new_body: str) -> str:
        """替换 prompt 文件中指定标题下的内容段落（通用）。

        Args:
            content: 完整 prompt 文本
            section_title: 段落标题（如 '# 用户当前状态'、'## 学习过程'）
            new_body: 段落新内容（不含标题）

        Returns:
            替换后的完整文本
        """
        pattern = rf'(?<={section_title}\n).*?(?=\n\n---|\Z)'
        if re.search(pattern, content, re.DOTALL):
            return re.sub(pattern, new_body.strip(), content, flags=re.DOTALL)
        return content

    def _build_user_context_section(
        self,
        learning_progress: Dict,
        skills_config: Dict,
    ) -> str:
        """基于学习进度构建用户画像段落。

        此方法在领域创建时和每次异步更新时被调用。
        输出的文本直接嵌入 system prompt 中。

        Args:
            learning_progress: 学习进度数据（同 learning_profile.json）
            skills_config: 领域技能配置

        Returns:
            用户画像段落文本
        """
        user = learning_progress.get('user', {})
        skills = learning_progress.get('skills', {})
        focus = learning_progress.get('current_focus', {})

        lines = []

        # 阶段
        phase = user.get('phase', '完全新手')
        lines.append(f"- 当前阶段：{phase}")

        # 核心技能评分
        core = skills.get('core', {})
        core_skills_list = (
            skills_config.get('skill_tree', {}).get('core_skills', [])
        )
        if core and core_skills_list:
            core_scores = [
                f"{s['name']}({core.get(s['id'], 0)}%)"
                for s in core_skills_list
                if s['id'] in core
            ]
            if core_scores:
                lines.append(f"- 技能进度：{'、'.join(core_scores)}")

            # 薄弱环节
            weak = [
                s['name'] for s in core_skills_list
                if core.get(s['id'], 100) < 60
            ]
            if weak:
                lines.append(f"- 待加强：{'、'.join(weak)}")

        # 当前训练重点
        priorities = focus.get('training_priorities', [])
        if priorities:
            lines.append(f"- 当前重点：{'、'.join(priorities[:2])}")

        # 知识盲区
        blind_spots = focus.get('blind_spots', [])
        if blind_spots:
            lines.append(f"- 知识盲区：{'、'.join(blind_spots[:3])}")

        return '\n'.join(lines) if lines else '(暂无学习数据)'

    def _build_learning_process_section(self, records) -> str:
        """构建学习过程段落的正文（计数行 + 记录行）。

        Args:
            records: learning_records 列表

        Returns:
            正文文本（不含标题）
        """
        if not records:
            return '（暂无学习记录）'

        lines = [f"（共 {len(records)} 条）"]
        for record in records:
            lines.append(f"- {record}")

        return '\n'.join(lines)