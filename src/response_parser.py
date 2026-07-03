"""
LLM响应解析模块
- 提取JSON代码块
- 提取进度数据
- 提取技能评分
"""
import json
import re
import logging
from typing import Dict, Optional, Any

logger = logging.getLogger(__name__)


class ResponseParser:
    @staticmethod
    def extract_json_str(response: str) -> Optional[str]:
        """从响应文本中提取JSON字符串（静态方法，可复用）"""
        json_match = re.search(r'```(?:json)?\s*(.*?)\s*```', response, re.DOTALL)
        if json_match:
            return json_match.group(1).strip()

        # 同时尝试匹配对象和数组，选择最先出现的外层结构
        obj_match = re.search(r'\{.*\}', response, re.DOTALL)
        arr_match = re.search(r'\[.*\]', response, re.DOTALL)

        if obj_match and arr_match:
            if obj_match.start() <= arr_match.start():
                return obj_match.group(0).strip()
            return arr_match.group(0).strip()
        if obj_match:
            return obj_match.group(0).strip()
        if arr_match:
            return arr_match.group(0).strip()
        return None

    @staticmethod
    def extract_json_from_response(response: str) -> Optional[Any]:
        """从响应中提取JSON（支持对象和数组）"""
        json_str = ResponseParser.extract_json_str(response)
        if json_str is None:
            return None

        json_str = json_str.replace('\n', ' ').strip()
        json_str = re.sub(r',\s*([}\]])', r'\1', json_str)
        json_str = re.sub(r',\s*$', '', json_str)

        try:
            parsed = json.loads(json_str)
            # 统一处理 session_update 包装
            if isinstance(parsed, dict) and 'session_update' in parsed:
                parsed = parsed['session_update']
            return parsed
        except json.JSONDecodeError:
            logger.warning("JSON 解析失败")
            return None
    
    def extract_progress(self, response: str, skills_config: Dict) -> Dict:
        """提取学习进度数据"""
        parsed = self.extract_json_from_response(response)
        if not parsed:
            logger.warning("未能从LLM响应解析出进度数据")
            return self._build_empty_progress(skills_config)
        
        result = self._extract_session_update(parsed)
        result['skill_scores'] = self._extract_skill_scores(parsed, skills_config)
        result['sub_skill_scores'] = self._extract_sub_skill_scores(parsed, skills_config)
        
        return result
    
    def _extract_session_update(self, parsed: Dict) -> Dict:
        """提取会话更新数据"""
        return {
            'current_stage': parsed.get('phase', parsed.get('stage', '完全新手')),
            'training': parsed.get('training', ''),
            'errors': parsed.get('errors', []),
            'suggestions': parsed.get('next_steps', parsed.get('suggestions', [])),
            'phase_note': parsed.get('phase_note', ''),
            'learning_records': parsed.get('learning_records', []),
        }
    
    def _extract_skill_scores(self, session: Dict, skills_config: Dict) -> Dict:
        """提取核心技能评分"""
        scores = {}
        skill_map = {}
        for skill in skills_config.get('skill_tree', {}).get('core_skills', []):
            skill_map[skill['id']] = skill
        
        raw = session.get('scores', session.get('skill_scores', {}))
        for skill_id, score in raw.items():
            if skill_id in skill_map:
                scores[skill_id] = max(0, min(100, int(score)))
        
        return scores
    
    def _extract_sub_skill_scores(self, session: Dict, skills_config: Dict) -> Dict:
        """提取子技能评分"""
        scores = {}
        groups = skills_config.get('skill_tree', {}).get('sub_skill_groups', [])
        
        category_map = {g['category_name']: g for g in groups}
        
        raw = session.get('analysis_sub_skills', session.get('sub_skill_scores', {}))
        for category, skills in raw.items():
            if category in category_map:
                group_skills = {s['id']: s for s in category_map[category].get('skills', [])}
                category_scores = {}
                for skill_id, score in skills.items():
                    if skill_id in group_skills:
                        category_scores[skill_id] = max(0, min(100, int(score)))
                scores[category] = category_scores
        
        return scores
    
    def _build_empty_progress(self, skills_config: Dict) -> Dict:
        """构建空进度数据"""
        return {
            'current_stage': '完全新手',
            'training': '',
            'errors': [],
            'suggestions': [],
            'phase_note': '',
            'skill_scores': {
                skill['id']: 0 for skill in skills_config.get('skill_tree', {}).get('core_skills', [])
            },
            'sub_skill_scores': {}
        }
