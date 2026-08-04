"""
学习进度管理模块
- 加载/保存学习档案
- 创建初始档案
- 更新进度
"""
import datetime
import json
import logging
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class LearningProfile:
    def __init__(self, domain_manager, config_manager=None):
        self.domain_manager = domain_manager
        self.config_manager = config_manager
        self.history_file = domain_manager.profile_dir / 'history.jsonl'
        self.learning_progress = self._load_learning_progress()
        self._history = self._load_history()
    
    def _load_learning_progress(self) -> Dict:
        """加载学习进度"""
        json_file = self.domain_manager.profile_dir / 'learning_profile.json'
        if not json_file.exists():
            return self._create_initial_profile()
        try:
            return json.loads(json_file.read_text(encoding='utf-8'))
        except (json.JSONDecodeError, OSError):
            return self._create_initial_profile()

    def reload(self):
        """切换领域后重新加载本领域的画像与历史

        DomainManager.switch_domain 只更新自身路径字段，本实例缓存的
        history_file/learning_progress/_history 仍是旧领域快照，必须显式刷新：
          - history_file 指向新领域 profile_dir
          - learning_progress 从新领域 learning_profile.json 重新加载
          - _history 从新领域 history.jsonl 重新加载
        供 src/api/domains.py 的 switch/create/delete 路由调用。
        """
        self.history_file = self.domain_manager.profile_dir / 'history.jsonl'
        self.learning_progress = self._load_learning_progress()
        self._history = self._load_history()
        logger.info(f"画像已重载 | 领域: {self.domain_manager.domain_id}")
    
    def _save_learning_progress(self):
        """保存学习进度（主文件不包含 history、version 等元数据）"""
        json_file = self.domain_manager.profile_dir / 'learning_profile.json'
        self.domain_manager.profile_dir.mkdir(parents=True, exist_ok=True)
        # 移除 LLM 不需要的元数据字段，降低 token 消耗
        exclude_keys = {'history', 'version'}
        snapshot = {k: v for k, v in self.learning_progress.items() if k not in exclude_keys}
        json_file.write_text(
            json.dumps(snapshot, ensure_ascii=False, indent=2),
            encoding='utf-8'
        )
    
    def _load_history(self) -> list:
        """从独立文件加载历史记录"""
        if not self.history_file.exists():
            # 兼容迁移：从主文件读取旧 history
            old_history = self.learning_progress.get('history', [])
            if old_history:
                self._migrate_history(old_history)
            return old_history
        try:
            entries = []
            for line in self.history_file.read_text(encoding='utf-8').strip().splitlines():
                if line.strip():
                    entries.append(json.loads(line))
            return entries
        except (json.JSONDecodeError, OSError) as e:
            logger.warning(f"加载历史记录失败: {e}")
            return []
    
    def _append_history(self, entry: dict):
        """追加一条历史记录到独立文件"""
        self.history_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.history_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
        self._history.append(entry)
    
    def _migrate_history(self, old_history: list):
        """将旧主文件中的 history 迁移到独立文件"""
        if not old_history:
            return
        self.history_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.history_file, 'w', encoding='utf-8') as f:
            for entry in old_history:
                f.write(json.dumps(entry, ensure_ascii=False) + '\n')
        logger.info(f"已迁移 {len(old_history)} 条历史记录到独立文件")
    
    def get_history(self) -> list:
        """获取完整历史记录"""
        return self._history
    
    def _create_initial_profile(self) -> Dict:
        """创建初始学习档案"""
        skills_config = self.domain_manager.skills_config

        core_skills = {}
        for skill in skills_config.get('skill_tree', {}).get('core_skills', []):
            core_skills[skill['id']] = skill.get('initial_score', 0)

        sub_skills = {}
        for group in skills_config.get('skill_tree', {}).get('sub_skill_groups', []):
            cat_skills = {}
            for skill in group.get('skills', []):
                cat_skills[skill['id']] = skill.get('initial_score', 0)
            sub_skills[group['category_name']] = cat_skills

        background = {}
        for field in skills_config.get('background_fields', []):
            background[field['id']] = field.get('default', '')

        return {
            "version": "2.0",
            "domain_id": self.domain_manager.domain_id,
            "last_updated": datetime.datetime.now().isoformat(),
            "user": {
                "phase": "完全新手",
                "goal": skills_config.get('goal_template', ''),
                "background": background,
                "preferences": {}
            },
            "skills": {
                "core": core_skills,
                "sub_skills": sub_skills
            },
            "current_focus": {
                "assessment": "",
                "training_priorities": [],
                "blind_spots": [],
                "next_steps": []
            },
            "learning_records": [],
            "topic_assessments": []
        }
    
    def update_progress(self, session_data: Dict, user_question: str = ""):
        """更新学习进度"""
        
        skill_scores = session_data.get('skill_scores', {})
        sub_skill_scores = session_data.get('sub_skill_scores', {})
        current_stage = session_data.get('current_stage', '')
        suggestions = session_data.get('suggestions', [])
        errors = session_data.get('errors', [])
        phase_note = session_data.get('phase_note', '')
        
        timestamp = datetime.datetime.now().strftime('%Y-%m-%d_%H:%M')
        
        history_entry = {
            'date': timestamp,
            'training': session_data.get('training', user_question[:30]),
            'scores': dict(skill_scores),
            'errors': errors[:3],
            'phase': current_stage,
            'phase_note': phase_note,
            'note': ''
        }
        
        # 追加到独立文件，不限制数量，LLM 可了解完整学习路线
        self._append_history(history_entry)
        
        core = self.learning_progress.setdefault('skills', {}).setdefault('core', {})
        for skill_id, score in skill_scores.items():
            if score > 0:
                current = core.get(skill_id, 0)
                if current == 0:
                    # 初始未评估，直接设置首次得分
                    core[skill_id] = max(0, min(100, int(score)))
                else:
                    # 已有分数，取历史最低值查漏补缺
                    core[skill_id] = min(current, max(0, min(100, int(score))))
        
        if sub_skill_scores:
            sub_skills = self.learning_progress.setdefault('skills', {}).setdefault('sub_skills', {})
            for category, skills in sub_skill_scores.items():
                if category not in sub_skills:
                    sub_skills[category] = {}
                for skill_id, score in skills.items():
                    if score > 0:
                        sub_skills[category][skill_id] = max(0, min(100, int(score)))
        
        if current_stage:
            self.learning_progress.setdefault('user', {})['phase'] = current_stage
        
        if suggestions:
            self.learning_progress.setdefault('current_focus', {})['next_steps'] = suggestions

        # ── 学习过程记录：追加本次新记录，超限则丢弃最旧条目 ──
        new_records = session_data.get('learning_records', [])
        if new_records:
            records = self.learning_progress.setdefault('learning_records', [])
            records.extend(new_records)
            # 从配置读取 MAX_RECORDS，默认 30
            max_records = 30
            if self.config_manager:
                try:
                    max_records = int(self.config_manager.get('MAX_RECORDS', '30'))
                except (ValueError, TypeError):
                    max_records = 30
            if len(records) > max_records:
                # 超限时丢弃最旧的 N 条 (N ≈ max_records // 6, 至少 1)
                discard = max(1, max_records // 6)
                keep = max_records - discard
                self.learning_progress['learning_records'] = records[-keep:]

        self._save_learning_progress()
    
    def set_initial_scores(self, skill_scores: Dict, mode: str = "assessment"):
        """设置初始分数（来自评估或手动设置）
        
        Args:
            skill_scores: 技能分数字典 {"skill_id": score}
            mode: 设置模式 (assessment/manual)
        """
        if not skill_scores:
            return
        
        core = self.learning_progress.setdefault('skills', {}).setdefault('core', {})
        for skill_id, score in skill_scores.items():
            validated_score = max(0, min(100, int(score)))
            core[skill_id] = validated_score
            logger.info(f"设置初始分数: {skill_id} = {validated_score}")
        
        self.learning_progress.setdefault('user', {})['learning_mode'] = mode
        self.learning_progress['user']['assessment_date'] = datetime.datetime.now().isoformat()
        
        self._save_learning_progress()
        logger.info(f"初始分数设置完成，模式: {mode}")
    
    def set_learning_mode(self, mode: str):
        """设置学习模式
        
        Args:
            mode: 学习模式 (beginner/review/focused)
        """
        valid_modes = ["beginner", "review", "focused"]
        if mode not in valid_modes:
            logger.warning(f"无效的学习模式: {mode}，使用默认值 beginner")
            mode = "beginner"
        
        self.learning_progress.setdefault('user', {})['learning_mode'] = mode
        self._save_learning_progress()
        logger.info(f"学习模式设置为: {mode}")
    
    def get_learning_mode(self) -> str:
        """获取当前学习模式
        
        Returns:
            学习模式 (beginner/review/focused)，默认 beginner
        """
        return self.learning_progress.get('user', {}).get('learning_mode', 'beginner')
    
    def get_weak_areas(self) -> List[str]:
        """获取薄弱环节（分数低于60的技能）
        
        Returns:
            薄弱环节技能ID列表
        """
        core = self.learning_progress.get('skills', {}).get('core', {})
        weak = [skill_id for skill_id, score in core.items() if score < 60]
        return weak
    
    def get_skill_scores_summary(self) -> str:
        """获取技能分数摘要
        
        Returns:
            格式化的技能分数摘要字符串
        """
        core = self.learning_progress.get('skills', {}).get('core', {})
        parts = []
        for skill in self.domain_manager.skills_config.get('skill_tree', {}).get('core_skills', []):
            score = core.get(skill['id'], 0)
            parts.append(f"{skill['name']}: {score}%")
        return "\n".join(parts)

    # ──────────────────────────────────────────────────────
    # 自由知识点评估记录（topic_assessments）
    # ──────────────────────────────────────────────────────

    def add_topic_assessment(
        self,
        topic: str,
        topic_analysis: Dict,
        assessment_result: Dict,
    ) -> None:
        """追加一次自由知识点评估记录到画像（不入 skills.core）

        Args:
            topic: 用户输入的原始主题文本
            topic_analysis: LLM 返回的主题分析（含 topic_name/topic_type/complexity）
            assessment_result: evaluate_answers 返回的评估结果
        """
        entry = {
            "topic": topic,
            "topic_name": topic_analysis.get("topic_name", topic),
            "topic_type": topic_analysis.get("topic_type", ""),
            "complexity": topic_analysis.get("complexity", ""),
            "assessed_at": datetime.datetime.now().isoformat(),
            "percentage": assessment_result.get("percentage", 0),
            "correct_count": assessment_result.get("correct_count", 0),
            "total_questions": assessment_result.get("total_questions", 0),
            "skill_scores": assessment_result.get("skill_scores", {}),
            "weak_areas": assessment_result.get("weak_areas", []),
            "wrong_questions_digest": [
                wq.get("question", "")[:60]
                for wq in assessment_result.get("wrong_questions", [])[:3]
            ],
        }
        records = self.learning_progress.setdefault("topic_assessments", [])
        records.append(entry)
        # 滑窗：最多保留 10 条，丢弃最旧
        if len(records) > 10:
            self.learning_progress["topic_assessments"] = records[-10:]
        self._save_learning_progress()
        logger.info(f"追加专题评估记录: {entry['topic_name']} | {entry['percentage']}%")

    def get_topic_assessments_summary(self) -> str:
        """返回最近 5 条历史专题评估的格式化摘要，供出题 prompt 注入

        Returns:
            格式化的历史专题评估摘要字符串；无记录时返回占位文本
        """
        records = self.learning_progress.get("topic_assessments", [])
        if not records:
            return "（暂无历史专题评估记录）"
        lines = []
        for r in records[-5:]:  # 注入最近 5 条，控制 token
            weak = ", ".join(r.get("weak_areas", [])) or "无"
            lines.append(
                f"- {r.get('topic_name', r.get('topic', ''))}"
                f"({r.get('topic_type', '')}, {r.get('complexity', '')}): "
                f"{r.get('percentage', 0)}% | 薄弱点: {weak}"
            )
        return "\n".join(lines)

    def get_learning_recommendations(self) -> List[str]:
        """获取学习建议"""
        focus = self.learning_progress.get('current_focus', {})
        next_steps = focus.get('next_steps', [])
        if next_steps:
            return next_steps
        
        domain_name = self.domain_manager.skills_config.get('domain_name', '学习')
        return [f'开始你的{domain_name}之旅吧！试着问我一个相关问题。']
    
    def get_skill_progress_summary(self) -> str:
        """获取技能进度摘要"""
        core = self.learning_progress.get('skills', {}).get('core', {})
        parts = []
        for skill in self.domain_manager.skills_config.get('skill_tree', {}).get('core_skills', []):
            score = core.get(skill['id'], 0)
            parts.append(f"{skill['name']}: {score}%")
        return " | ".join(parts)
    
    
