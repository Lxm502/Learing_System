"""
知识总结模块
- 收集会话历史
- 智能去重和精简
- 调用LLM生成总结
- 保存总结结果
"""
import json
import re
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class KnowledgeSummarizer:
    def __init__(self, llm_client, base_dir: Path, config_manager=None):
        self.llm_client = llm_client
        self.base_dir = base_dir
        self.sessions_dir = base_dir / 'sessions'
        self.profiles_dir = base_dir / 'profiles'
        self.config_manager = config_manager
    
    def _get_max_messages(self) -> int:
        """获取最大消息数配置"""
        if self.config_manager:
            return int(self.config_manager.get("LEARNING_TRAJECTORY_LIMIT", 30))
        return 30
    
    def get_total_session_count(self, domain_id: str) -> int:
        """获取某个领域的总会话数"""
        sessions_dir = self.sessions_dir / domain_id
        if not sessions_dir.exists():
            return 0
        
        count = 0
        for date_dir in sessions_dir.iterdir():
            if date_dir.is_dir():
                for session_file in date_dir.iterdir():
                    if session_file.name.endswith('_session-notes.md'):
                        count += 1
        return count
    
    async def summarize_knowledge(self, domain_id: str, session_count: int = None) -> Dict:
        """执行知识总结"""
        sessions_dir = self.sessions_dir / domain_id
        if not sessions_dir.exists():
            return {"error": "该领域暂无学习记录", "total_count": 0}
        
        total_count = self.get_total_session_count(domain_id)
        if total_count == 0:
            return {"error": "该领域暂无学习记录", "total_count": 0}
        
        max_msgs = session_count if session_count else self._get_max_messages()
        max_msgs = min(max_msgs, total_count)
        
        all_messages = self._collect_recent_session_messages(sessions_dir, max_msgs)
        if not all_messages:
            return {"error": "无可总结的内容", "total_count": total_count}
        
        condensed = self._condense_messages(all_messages)
        if not condensed:
            return {"error": "无可总结的内容", "total_count": total_count}
        
        period = self._calculate_learning_period(all_messages)
        prompt = self._build_summary_prompt(condensed, domain_id, period)
        
        try:
            summary_result = await self._call_llm_for_summary(prompt)
        except (ValueError, RuntimeError, httpx.HTTPError, asyncio.TimeoutError, json.JSONDecodeError) as e:
            logger.error(f"LLM总结失败: {e}", exc_info=True)
            return {"error": f"总结失败: {str(e)}", "total_count": total_count}
        
        summary_data = {
            "domain_id": domain_id,
            "last_updated": datetime.now().isoformat(),
            "summary": summary_result,
            "session_count": len(all_messages),
            "period": period,
            "total_count": total_count,
            "submitted_count": len(all_messages)
        }
        
        self._save_summary(domain_id, summary_data)
        
        return summary_data
    
    def _collect_recent_session_messages(self, sessions_dir: Path, limit: int) -> List[Dict]:
        """收集最近的会话消息(按时间倒序取limit条)"""
        all_files = []
        
        for date_dir in sorted(sessions_dir.iterdir()):
            if date_dir.is_dir():
                for session_file in sorted(date_dir.iterdir()):
                    if session_file.name.endswith('_session-notes.md'):
                        all_files.append((date_dir.name, session_file))
        
        all_files = sorted(all_files, key=lambda x: (x[0], x[1].name))
        
        if len(all_files) > limit:
            all_files = all_files[-limit:]
        
        messages = []
        for date_name, session_file in all_files:
            content = session_file.read_text(encoding='utf-8')
            user_match = re.search(r'## 用户问题\n(.*?)(?=\n## AI回答)', content, re.DOTALL)
            ai_match = re.search(r'## AI回答\n(.+)', content, re.DOTALL)
            
            if user_match and ai_match:
                messages.append({
                    "date": date_name,
                    "user": user_match.group(1).strip(),
                    "assistant": ai_match.group(1).strip()
                })
        
        logger.info(f"收集最近会话 | 领域: {sessions_dir.name} | 总会话数: {len(all_files)} | 取最近: {limit} 条 | 实际: {len(messages)} 条")
        return messages
    
    def _condense_messages(self, messages: List[Dict]) -> List[Dict]:
        """精简会话消息,减少重复和token使用"""
        if not messages:
            return []
        
        condensed = []
        seen_user_questions = set()
        
        for msg in messages:
            user_summary = self._extract_key_points(msg['user'])
            user_hash = hash(user_summary)
            
            if user_hash in seen_user_questions:
                continue
            
            seen_user_questions.add(user_hash)
            
            ai_summary = self._extract_knowledge_points(msg['assistant'])
            
            if len(user_summary) > 10 and len(ai_summary) > 50:
                condensed.append({
                    "date": msg['date'],
                    "user_summary": user_summary[:200],
                    "ai_key_points": ai_summary[:500]
                })
        
        logger.info(f"精简会话消息 | 原始: {len(messages)} | 精简后: {len(condensed)}")
        return condensed
    
    def _extract_key_points(self, text: str) -> str:
        """提取用户问题的关键点"""
        text = text.strip()
        text = re.sub(r'#.*$', '', text, flags=re.MULTILINE)
        text = re.sub(r'[*_`~]', '', text)
        text = re.sub(r'\n+', ' ', text)
        return text.strip()
    
    def _extract_knowledge_points(self, text: str) -> str:
        """提取AI回答的核心知识点"""
        text = re.sub(r'```[\s\S]*?```', '', text)
        text = re.sub(r'{"[\s\S]*?}', '', text)
        text = re.sub(r'\n\s*[-*]\s*', '\n• ', text)
        lines = text.split('\n')
        meaningful_lines = [line for line in lines if line.strip() and len(line.strip()) > 20]
        return '\n'.join(meaningful_lines[:20])
    
    def _build_summary_prompt(self, condensed_messages: List[Dict], domain_id: str, period: str) -> str:
        """构建总结Prompt"""
        prompt = f"""你是一个专业的知识总结助手。请根据以下学习对话记录,生成一份系统化的知识总结。

领域: {domain_id}
学习周期: {period}
对话数量: {len(condensed_messages)} 次

要求:
1. 按知识模块分类总结
2. 突出核心概念和关键技能
3. 指出学习进度和薄弱环节
4. 使用Markdown格式
5. 语言简洁,重点突出
6. 给出后续学习建议

学习对话记录(已精简):

"""
        
        for i, msg in enumerate(condensed_messages, 1):
            prompt += f"\n### 对话 {i} [{msg['date']}]"
            prompt += f"\n**用户**: {msg['user_summary']}"
            prompt += f"\n**核心知识点**: {msg['ai_key_points']}\n"
        
        prompt += """

请生成知识总结(使用Markdown格式):
"""
        
        return prompt
    
    async def _call_llm_for_summary(self, prompt: str) -> str:
        """调用LLM进行总结"""
        messages = [{"role": "user", "content": prompt}]
        # 知识总结不限制 max_tokens，防止结果被截断
        return await self.llm_client.chat(messages, temperature=0.5, max_tokens=None)
    
    def _calculate_learning_period(self, messages: List[Dict]) -> str:
        """计算学习周期"""
        if not messages:
            return "未知"
        
        dates = [msg['date'] for msg in messages]
        first_date = min(dates)
        last_date = max(dates)
        
        try:
            d1 = datetime.strptime(first_date, '%Y-%m-%d')
            d2 = datetime.strptime(last_date, '%Y-%m-%d')
            days = (d2 - d1).days + 1
            
            if days <= 7:
                return f"学习{days}天"
            elif days <= 30:
                weeks = days // 7
                return f"学习{weeks}周"
            else:
                months = days // 30
                return f"学习{months}个月"
        except (ValueError, TypeError):
            return "未知"
    
    def _save_summary(self, domain_id: str, summary_data: Dict):
        """保存总结结果"""
        profile_dir = self.profiles_dir / domain_id
        profile_dir.mkdir(parents=True, exist_ok=True)
        
        summary_file = profile_dir / 'knowledge_summary.json'
        summary_file.write_text(
            json.dumps(summary_data, ensure_ascii=False, indent=2),
            encoding='utf-8'
        )
        
        logger.info(f"知识总结已保存 | 领域: {domain_id} | 文件: {summary_file}")
    
    def get_summary(self, domain_id: str) -> Optional[Dict]:
        """获取已有的知识总结"""
        summary_file = self.profiles_dir / domain_id / 'knowledge_summary.json'
        
        if summary_file.exists():
            return json.loads(summary_file.read_text(encoding='utf-8'))
        
        return None
    
    def get_all_domain_summaries(self) -> List[Dict]:
        """获取所有领域的知识总结列表"""
        domains_dir = self.base_dir / 'domains'
        profiles_dir = self.profiles_dir
        
        summaries = []
        
        if not domains_dir.exists():
            return summaries
        
        for domain_dir in sorted(domains_dir.iterdir()):
            if domain_dir.is_dir():
                domain_id = domain_dir.name
                summary_file = profiles_dir / domain_id / 'knowledge_summary.json'
                
                if summary_file.exists():
                    summary_data = json.loads(summary_file.read_text(encoding='utf-8'))
                    
                    domain_name = domain_id
                    skills_file = domain_dir / 'skills.json'
                    if skills_file.exists():
                        skills_config = json.loads(skills_file.read_text(encoding='utf-8'))
                        domain_name = skills_config.get('domain_name', domain_id)
                    
                    summaries.append({
                        "domain_id": domain_id,
                        "domain_name": domain_name,
                        "period": summary_data.get("period", ""),
                        "last_updated": summary_data.get("last_updated", ""),
                        "session_count": summary_data.get("session_count", 0)
                    })
        
        return summaries
