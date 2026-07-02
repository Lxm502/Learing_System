"""
LLMClient 测试
- 配置刷新
- 请求数据构建
- 超时配置
- 连接池管理
"""
import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from pathlib import Path


class TestLLMClient:
    def test_init_without_config(self):
        """测试无配置时的初始化"""
        from src.llm_client import LLMClient
        client = LLMClient()
        assert client.model_name == "qwen3.6-flash-2026-04-16"
        assert client.api_key == ""
        assert client.base_url == ""

    def test_init_with_config(self, config_manager):
        """测试带配置的初始化"""
        from src.llm_client import LLMClient
        client = LLMClient(config_manager)
        # 配置刷新后应加载测试配置
        assert client.api_key == "test-key-123"

    def test_refresh_config(self, config_manager):
        """测试配置刷新"""
        from src.llm_client import LLMClient
        client = LLMClient(config_manager)
        assert client.model_name == "qwen-test"
        assert client.api_key == "test-key-123"
        assert "test.example.com" in client.base_url

    def test_build_request_data(self):
        """测试构建请求数据"""
        from src.llm_client import LLMClient
        client = LLMClient()

        messages = [
            {"role": "system", "content": "You are a helpful assistant"},
            {"role": "user", "content": "Hello"}
        ]
        data = client._build_request_data(messages, stream=True, temperature=0.3)

        assert data["model"] == "qwen3.6-flash-2026-04-16"
        assert data["messages"] == messages
        assert data["temperature"] == 0.3
        assert data["top_p"] == 0.8
        assert data["stream"] is True

    def test_build_request_data_with_max_tokens(self):
        """测试带 max_tokens 的请求构建"""
        from src.llm_client import LLMClient
        client = LLMClient()

        messages = [{"role": "user", "content": "Hi"}]
        data = client._build_request_data(messages, max_tokens=100)

        assert data["max_tokens"] == 100

    def test_build_request_data_default_temperature(self):
        """测试默认温度参数"""
        from src.llm_client import LLMClient
        client = LLMClient()

        messages = [{"role": "user", "content": "Hi"}]
        data = client._build_request_data(messages, stream=False)

        assert data["temperature"] == 0.3

    def test_get_timeout_default(self):
        """测试默认超时时间"""
        from src.llm_client import LLMClient
        client = LLMClient()
        timeout = client._get_timeout()
        assert timeout == 60

    def test_get_timeout_from_config(self, config_manager):
        """测试从配置读取超时时间"""
        from src.llm_client import LLMClient
        client = LLMClient(config_manager)
        timeout = client._get_timeout()
        assert timeout == 60

    def test_get_client_pool_reuse(self):
        """测试连接池复用"""
        from src.llm_client import LLMClient
        import httpx
        client = LLMClient()

        c1 = client._get_client()
        c2 = client._get_client()
        assert c1 is c2
        assert isinstance(c1, httpx.AsyncClient)

    @pytest.mark.asyncio
    async def test_close_client(self):
        """测试关闭连接池"""
        from src.llm_client import LLMClient
        client = LLMClient()

        c = client._get_client()
        assert client._client is not None

        await client.close()
        assert client._client is None

    @pytest.mark.asyncio
    async def test_close_idempotent(self):
        """测试重复关闭连接池"""
        from src.llm_client import LLMClient
        client = LLMClient()

        await client.close()
        await client.close()  # 不应抛出异常
        assert client._client is None

    def test_verify_dir_created(self):
        """测试验证日志目录创建"""
        from src.llm_client import _VERIFY_DIR
        assert _VERIFY_DIR.exists()
        assert _VERIFY_DIR.name == 'llm_payloads'

    def test_client_pool_recreate_after_close(self):
        """测试关闭后重新创建连接池"""
        from src.llm_client import LLMClient
        import pytest_asyncio
        import asyncio

        client = LLMClient()
        c1 = client._get_client()

        asyncio.run(client.close())

        c2 = client._get_client()
        assert c2 is not c1
        assert client._client is not None