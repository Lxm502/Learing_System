"""
Prompt构建模块
- 解析Prompt变量
- 构建Prompt
- 构建学习轨迹
"""
import json
import logging
from pathlib import Path
from typing import Dict

logger = logging.getLogger(__name__)


class PromptBuilder:
    def __init__(self, domain_manager, learning_profile, config_manager=None):
        self.domain_manager = domain_manager
        self.learning_profile = learning_profile
        self.config_manager = config_manager

    def _resolve_prompt_variables(self) -> Dict:
        """解析Prompt变量"""
        variables = {}
        skills_config = self.domain_manager.skills_config
        learning_progress = self.learning_profile.learning_progress

        variables['domain_name'] = skills_config.get('domain_name', '学习')
        variables['goal'] = skills_config.get('goal_template', '')

        categories = skills_config.get('knowledge_system', {}).get('categories', [])
        if categories:
            knowledge_parts = ["## 知识体系（覆盖范围一览）"]
            for cat in categories:
                knowledge_parts.append(f"\n### {cat['name']}")
                for skill in cat.get('skills', []):
                    knowledge_parts.append(f"- {skill}")
            variables['knowledge_hierarchy'] = '\n'.join(knowledge_parts)
        else:
            variables['knowledge_hierarchy'] = '暂无知识体系'

        context_parts = []

        user = learning_progress.get('user', {})
        focus = learning_progress.get('current_focus', {})
        phase_label = user.get('phase', '完全新手')

        status_lines = [
            f"- 当前阶段：{phase_label}",
            f"- 当前训练重点：{', '.join(focus.get('training_priorities', ['基础概念'])[:2])}",
        ]
        blind_spots = focus.get('blind_spots', [])
        if blind_spots:
            status_lines.append(f"- 知识盲区：{', '.join(blind_spots[:3])}")

        context_parts.append("## 用户当前能力画像")
        context_parts.append('\n'.join(status_lines))

        background = user.get('background', {})
        bg_lines = []
        for field in skills_config.get('background_fields', []):
            value = background.get(field['id'], field.get('default', '未设置'))
            if value and value not in ('', '未设置'):
                bg_lines.append(f"- {field['name']}：{value}")
        if bg_lines:
            context_parts.append("## 用户学习背景")
            context_parts.append('\n'.join(bg_lines))

        core_skills = learning_progress.get('skills', {}).get('core', {})
        skill_parts = []
        for skill in skills_config.get('skill_tree', {}).get('core_skills', []):
            score = core_skills.get(skill['id'], 0)
            skill_parts.append(f"{skill['name']}({score}%)")
        if skill_parts:
            context_parts.append("## 技能进度\n" + ', '.join(skill_parts))

        sub_skills_data = learning_progress.get('skills', {}).get('sub_skills', {})
        sub_groups = skills_config.get('skill_tree', {}).get('sub_skill_groups', [])
        if sub_groups:
            sub_skill_sections = []
            for group in sub_groups:
                group_skills = sub_skills_data.get(group['category_name'], {})
                group_parts = []
                has_progress = False
                for skill in group.get('skills', []):
                    score = group_skills.get(skill['id'], 0)
                    group_parts.append(f"{skill['name']}({score}%)")
                    if score > 0:
                        has_progress = True
                if not has_progress:
                    continue
                sub_skill_sections.append(f"### {group['category_name']}\n" + ', '.join(group_parts))
            if sub_skill_sections:
                context_parts.append("## 知识点进度\n" + '\n\n'.join(sub_skill_sections))

        weak_areas = self.learning_profile.get_weak_areas()
        if weak_areas:
            context_parts.append("## 薄弱环节\n" + ', '.join(f"{a}(弱)" for a in weak_areas))

        trajectory = self._build_learning_trajectory()
        if trajectory:
            context_parts.append(trajectory)

        next_steps = focus.get('next_steps', [])
        if next_steps:
            context_parts.append("## 下一步建议")
            for i, step in enumerate(next_steps[:3], 1):
                context_parts.append(f"{i}. {step}")

        summary_file = self.domain_manager.profile_dir / 'knowledge_summary.json'
        if summary_file.exists():
            try:
                summary_data = json.loads(summary_file.read_text(encoding='utf-8'))
                summary_text = summary_data.get('summary', {})
                if isinstance(summary_text, dict):
                    summary_text = summary_text.get('summary', '') or summary_text.get('key_points', '')
                if summary_text:
                    context_parts.append(f"## 前期知识总结\n{summary_text}")
            except (json.JSONDecodeError, OSError):
                pass

        variables['context'] = '\n\n'.join(context_parts)

        # ── 学习过程段落 ──
        learning_records = learning_progress.get('learning_records', [])
        if learning_records:
            record_lines = [
                f"## 学习过程",
                f"（共 {len(learning_records)} 条）",
            ]
            for record in learning_records:
                record_lines.append(f"- {record}")
            variables['learning_process_section'] = '\n'.join(record_lines)
        else:
            variables['learning_process_section'] = '## 学习过程\n（暂无学习记录）'
        
        variables['phase'] = user.get('phase', '完全新手')
        variables['phase_label'] = variables['phase']

        variables['skill_scores_summary'] = self.learning_profile.get_skill_scores_summary()
        variables['weak_areas'] = ', '.join(self.learning_profile.get_weak_areas()) if self.learning_profile.get_weak_areas() else '无明显薄弱区域'

        core_skills_json_lines = []
        for skill in skills_config.get('skill_tree', {}).get('core_skills', []):
            core_skills_json_lines.append(f'        "{skill["id"]}": 数值,')
        variables['core_skills_json'] = '\n'.join(core_skills_json_lines)

        sub_skills_json_groups = []
        for group in skills_config.get('skill_tree', {}).get('sub_skill_groups', []):
            group_lines = []
            for skill in group.get('skills', []):
                group_lines.append(f'          "{skill["id"]}": 数值,')
            sub_skills_json_groups.append(f'        "{group["category_name"]}": {{\n' + '\n'.join(group_lines) + '\n        }')
        variables['sub_skills_json'] = ',\n'.join(sub_skills_json_groups) if sub_skills_json_groups else '        "暂无子技能": 数值'

        skill_tree = skills_config.get('skill_tree', {})
        core = [s['name'] for s in skill_tree.get('core_skills', [])]
        groups = skill_tree.get('sub_skill_groups', [])
        sub = []
        for g in groups:
            for s in g.get('skills', []):
                sub.append(s['name'])
        knowledge_map_parts = []
        if core:
            knowledge_map_parts.append(f"核心技能：{', '.join(core)}")
        if sub:
            knowledge_map_parts.append(f"知识点：{', '.join(sub)}")
        variables['knowledge_map'] = '\n'.join(knowledge_map_parts)

        phase_defs = skills_config.get('phase_definitions', [])
        if phase_defs:
            def_parts = [f"{p['name']}({p['range'][0]}-{p['range'][1]}%)" for p in phase_defs]
            variables['phase_definitions'] = ' / '.join(def_parts)
        else:
            variables['phase_definitions'] = '完全新手 / 入门 / 进阶 / 精通'

        return variables
    
    def _build_prompt(self) -> str:
        """从 system_prompt.txt 加载模板，替换变量后返回"""
        from src.prompt_loader import PromptLoader
        loader = PromptLoader.get_instance(self.domain_manager.base_dir)
        content = loader.load('system_prompt')
        variables = self._resolve_prompt_variables()
        return self._safe_format(content, variables)

    @staticmethod
    def _safe_format(template: str, variables: Dict[str, str]) -> str:
        """安全的变量替换：只替换明确提供的变量"""
        result = template
        for key, value in variables.items():
            result = result.replace('{' + key + '}', str(value))
        return result
    
    def _build_learning_trajectory(self) -> str:
        """构建学习轨迹"""
        history = self.learning_profile.get_history()
        if not history:
            return ""
        
        sorted_history = sorted(history, key=lambda x: x.get('date', ''))
        
        lines = []
        lines.append("## 学习历史轨迹")
        lines.append("")
        lines.append(f"### 时间线（共 {len(sorted_history)} 条记录）")
        lines.append("")
        for entry in sorted_history:
            date = entry.get('date', '')
            short_ts = date.split('_')[1] if '_' in date else date
            training = entry.get('training', '')
            if training:
                lines.append(f"- [{short_ts}] {training}")
        lines.append("")
        
        core_skills_config = self.domain_manager.skills_config.get('skill_tree', {}).get('core_skills', [])
        if len(sorted_history) >= 2 and core_skills_config:
            lines.append("### 技能趋势")
            lines.append("")
            for skill in core_skills_config[:6]:
                skill_id = skill['id']
                values = []
                for entry in sorted_history:
                    scores = entry.get('scores', {})
                    if skill_id in scores:
                        values.append(scores[skill_id])
                if values:
                    first, last = values[0], values[-1]
                    if last > first:
                        trend = f"上升 {last - first}%"
                    elif last < first:
                        trend = f"下降 {first - last}%"
                    else:
                        trend = "持平"
                    pts = ' → '.join(f"{v}%" for v in values)
                    lines.append(f"- **{skill['name']}**：{pts} → {last}%（{trend}）")
            lines.append("")
        
        error_freq = {}
        for entry in sorted_history:
            for err in entry.get('errors', []):
                err = err.strip()
                if err:
                    if err not in error_freq:
                        error_freq[err] = []
                    error_freq[err].append(entry.get('date', ''))
        
        repeated = {k: v for k, v in error_freq.items() if len(v) >= 2}
        if repeated:
            lines.append("### 反复薄弱点")
            lines.append("")
            for key, occ in sorted(repeated.items(), key=lambda x: -len(x[1])):
                lines.append(f"- **{key}**（出现 {len(occ)} 次）")
            lines.append("")
        
        return '\n'.join(lines)
