"""
会话历史加载和解析模块
- 加载最近N轮会话
- 加载最近会话
- 加载全部会话
- 加载今日会话
"""
import re
import logging
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class SessionLoader:
    def __init__(self, base_dir: Path):
        self.base_dir = base_dir
        self.sessions_dir = base_dir / 'sessions'
    
    def _find_session_files(self, domain_id: str, reverse: bool = True, limit: int = None) -> List[Path]:
        """查找会话文件"""
        domain_sessions_dir = self.sessions_dir / domain_id
        if not domain_sessions_dir.exists():
            return []

        session_files = []
        for date_dir in sorted(domain_sessions_dir.iterdir(), reverse=reverse):
            if date_dir.is_dir():
                for session_file in sorted(date_dir.iterdir(), reverse=reverse):
                    if session_file.name.endswith('_session-notes.md'):
                        session_files.append(session_file)
                        if limit and len(session_files) >= limit:
                            return session_files
            if limit and len(session_files) >= limit:
                return session_files

        return session_files
    
    def _parse_session_file(self, file_path: Path, for_history: bool = True) -> Dict:
        """解析单个会话文件"""
        try:
            content = file_path.read_text(encoding='utf-8')
            
            user_match = re.search(r'## 用户问题\n(.*?)(?=\n## AI回答)', content, re.DOTALL)
            
            if for_history:
                ai_match = re.search(r'## AI回答\n(.*?)(?=\s*### (?:思考过程|错误点)|\Z)', content, re.DOTALL)
            else:
                ai_match = re.search(r'## AI回答\n(.+)', content, re.DOTALL)
            
            user_content = user_match.group(1).strip() if user_match else ""
            ai_content = ai_match.group(1).strip() if ai_match else ""
            
            return {
                "user": user_content,
                "assistant": ai_content,
                "raw_content": content
            }
        except (OSError, UnicodeDecodeError) as e:
            logger.warning(f"解析会话文件失败 {file_path.name}: {e}")
            return {"user": "", "assistant": "", "raw_content": ""}
    
    def get_sessions_history(self, limit: int = 3, domain_id: str = None) -> List[Dict]:
        """获取最近N个会话记录，按时间顺序拼接(用于LLM上下文)"""
        if not domain_id:
            return []

        session_files = self._find_session_files(domain_id, reverse=True, limit=limit)
        if not session_files:
            logger.debug(f"无历史会话文件 | 领域: {domain_id}")
            return []

        session_files.reverse()
        logger.debug(f"加载历史会话 | 领域: {domain_id} | 文件数: {len(session_files)} | limit: {limit}")
        
        result = []
        
        for i, session_file in enumerate(session_files):
            parsed = self._parse_session_file(session_file, for_history=True)
            user_content = parsed["user"]
            ai_content = parsed["assistant"]
            raw_content = parsed["raw_content"]
            
            if i < len(session_files) - 1:
                if user_content:
                    result.append({"role": "user", "content": user_content})
                if ai_content:
                    result.append({"role": "assistant", "content": ai_content})
            else:
                if user_content:
                    result.append({"role": "user", "content": user_content})
                
                ai_parts = []
                if ai_content:
                    ai_parts.append(ai_content)
                
                error_match = re.search(r'### 错误点\n(.*?)(?=\n### 能力评分)', raw_content, re.DOTALL)
                if error_match:
                    error_content = error_match.group(1).strip()
                    if error_content:
                        ai_parts.append("【上一轮错误点】\n" + error_content)
                
                next_match = re.search(r'### 下一步建议\n(.*?)(?=\n---|\Z)', raw_content, re.DOTALL)
                if next_match:
                    next_content = next_match.group(1).strip()
                    if next_content:
                        ai_parts.append("【上一轮下一步建议】\n" + next_content)
                
                if ai_parts:
                    result.append({"role": "assistant", "content": "\n\n".join(ai_parts)})
        
        return result
    
    def get_last_session_messages(self, domain_id: str = None) -> List[Dict]:
        """获取最近一次会话的消息(用于前端显示)"""
        if not domain_id:
            return []
        
        all_files = self._find_session_files(domain_id, reverse=True)
        if not all_files:
            logger.debug(f"无历史会话文件 | 领域: {domain_id}")
            return []
        
        messages = []
        latest_file = all_files[0]
        parsed = self._parse_session_file(latest_file, for_history=False)
        
        if parsed["user"]:
            messages.append({"role": "user", "content": parsed["user"]})
        if parsed["assistant"]:
            messages.append({"role": "assistant", "content": parsed["assistant"]})
        
        logger.debug(f"加载最近会话 | 领域: {domain_id} | 文件: {latest_file.name} | 消息数: {len(messages)}")
        return messages
    
    def get_all_session_messages(self, max_sessions: int = 50, domain_id: str = None) -> List[Dict]:
        """获取所有会话消息(按时间正序)"""
        if not domain_id:
            return []
        
        all_files = self._find_session_files(domain_id, reverse=False)
        total_files = len(all_files)
        all_files = all_files[-max_sessions:]
        logger.debug(f"加载全部会话 | 领域: {domain_id} | 总文件: {total_files} | 取最近: {max_sessions} 个")
        
        messages = []
        error_count = 0
        for session_file in all_files:
            parsed = self._parse_session_file(session_file, for_history=False)
            if parsed["user"]:
                messages.append({"role": "user", "content": parsed["user"]})
            if parsed["assistant"]:
                messages.append({"role": "assistant", "content": parsed["assistant"]})
        
        logger.debug(f"会话加载完成 | 领域: {domain_id} | 消息数: {len(messages) // 2}")
        return messages
    
    def get_today_messages(self, domain_id: str = None) -> List[Dict]:
        """获取今日会话消息"""
        import datetime
        if not domain_id:
            return []
        
        today = datetime.datetime.now().strftime('%Y-%m-%d')
        sessions_dir = self.sessions_dir / domain_id / today
        messages = []
        
        if sessions_dir.exists():
            for f in sorted(sessions_dir.iterdir()):
                if f.name.endswith('_session-notes.md'):
                    parsed = self._parse_session_file(sessions_dir / f, for_history=False)
                    if parsed["user"]:
                        messages.append({"role": "user", "content": parsed["user"]})
                    if parsed["assistant"]:
                        messages.append({"role": "assistant", "content": parsed["assistant"]})
        
        return messages
