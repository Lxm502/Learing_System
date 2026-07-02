"""
SessionLoader 测试
- 查找会话文件
- 解析会话文件
- 获取历史会话
- 获取今日/最近/全部消息
- 异常处理
"""
import json
import pytest
from pathlib import Path


class TestSessionLoader:
    def test_init(self, session_loader, setup_domain):
        """测试初始化"""
        assert session_loader.base_dir == setup_domain['base_dir']
        assert session_loader.sessions_dir == setup_domain['base_dir'] / 'sessions'

    def test_find_session_files(self, session_loader, sample_session_file, setup_domain):
        """测试查找会话文件"""
        files = session_loader._find_session_files('python')
        assert len(files) >= 1
        assert files[0].name == '10-00-00_session-notes.md'

    def test_find_session_files_limit(self, session_loader, setup_domain):
        """测试限制查找数量"""
        # 创建多个会话文件
        session_dir = setup_domain['sessions_dir'] / 'python' / '2026-06-03'
        session_dir.mkdir(parents=True, exist_ok=True)
        for i in range(5):
            f = session_dir / f'{10+i:02d}-00-00_session-notes.md'
            f.write_text("## 用户问题\n测试\n\n## AI回答\n测试回答\n\n---\n", encoding='utf-8')

        files = session_loader._find_session_files('python', reverse=True, limit=3)
        assert len(files) == 3

    def test_find_session_files_nonexistent_domain(self, session_loader):
        """测试不存在的领域返回空列表"""
        files = session_loader._find_session_files('nonexistent')
        assert files == []

    def test_parse_session_file(self, session_loader, sample_session_file):
        """测试解析会话文件"""
        parsed = session_loader._parse_session_file(sample_session_file, for_history=True)
        assert parsed['user'] == '什么是Python变量？'
        assert 'Python变量用于存储数据' in parsed['assistant']
        assert 'raw_content' in parsed

    def test_get_sessions_history(self, session_loader, sample_session_file):
        """测试获取最近会话历史"""
        history = session_loader.get_sessions_history(limit=1, domain_id='python')
        assert len(history) >= 1
        # 检查是否有 user 和 assistant 角色
        roles = [msg['role'] for msg in history]
        assert 'user' in roles

    def test_get_sessions_history_empty(self, session_loader):
        """测试领域为空时返回空列表"""
        history = session_loader.get_sessions_history(limit=3, domain_id='')
        assert history == []

    def test_get_last_session_messages(self, session_loader, sample_session_file):
        """测试获取最近一次会话消息"""
        messages = session_loader.get_last_session_messages(domain_id='python')
        assert len(messages) >= 1
        assert messages[0]['role'] in ('user', 'assistant')

    def test_get_last_session_messages_empty(self, session_loader):
        """测试无会话时返回空列表"""
        messages = session_loader.get_last_session_messages(domain_id='')
        assert messages == []

    def test_get_today_messages(self, session_loader, sample_session_file):
        """测试获取今日消息"""
        messages = session_loader.get_today_messages(domain_id='python')
        assert len(messages) >= 1
        assert messages[0]['role'] == 'user'

    def test_get_today_messages_empty(self, session_loader):
        """测试无今日消息时返回空列表"""
        messages = session_loader.get_today_messages(domain_id='empty_domain')
        assert messages == []

    def test_get_all_session_messages(self, session_loader, sample_session_file):
        """测试获取全部会话消息"""
        messages = session_loader.get_all_session_messages(max_sessions=10, domain_id='python')
        assert len(messages) >= 1

    def test_get_all_session_messages_empty(self, session_loader):
        """测试无会话时返回空列表"""
        messages = session_loader.get_all_session_messages(domain_id='')
        assert messages == []

    def test_parse_session_file_with_error_section(self, session_loader, setup_domain):
        """测试包含错误点的会话文件解析"""
        session_dir = setup_domain['sessions_dir'] / 'python' / '2026-06-03'
        session_dir.mkdir(parents=True, exist_ok=True)
        error_file = session_dir / '11-00-00_session-notes.md'
        error_file.write_text(
            "## 用户问题\n什么是递归？\n\n"
            "## AI回答\n递归是函数调用自身。\n\n"
            "### 思考过程\n解释递归概念\n\n"
            "### 错误点\n对递归终止条件理解不足\n\n"
            "### 能力评分\n语法基础：40%\n\n"
            "### 下一步建议\n练习斐波那契数列\n\n---\n",
            encoding='utf-8'
        )

        parsed = session_loader._parse_session_file(error_file, for_history=True)
        assert parsed['user'] == '什么是递归？'
        assert parsed['assistant'] is not None

    def test_parse_malformed_file(self, session_loader, setup_domain):
        """测试解析格式错误的文件"""
        session_dir = setup_domain['sessions_dir'] / 'python' / '2026-06-03'
        session_dir.mkdir(parents=True, exist_ok=True)
        bad_file = session_dir / 'bad_session-notes.md'
        bad_file.write_text("no proper format", encoding='utf-8')

        parsed = session_loader._parse_session_file(bad_file, for_history=True)
        assert parsed['user'] == ''
        assert parsed['assistant'] == ''

    def test_parse_non_md_file(self, session_loader, setup_domain):
        """测试非 md 文件不被识别"""
        session_dir = setup_domain['sessions_dir'] / 'python' / '2026-06-03'
        session_dir.mkdir(parents=True, exist_ok=True)
        non_md = session_dir / 'note.txt'
        non_md.write_text("some text", encoding='utf-8')

        # _find_session_files 只匹配 _session-notes.md
        files = session_loader._find_session_files('python')
        names = [f.name for f in files]
        assert 'note.txt' not in names