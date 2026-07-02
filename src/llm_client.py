"""
LLM客户端模块
- 支持多提供商(OpenAI兼容API)
- 流式调用
- 非流式调用
- 连接池复用
- 可配置超时和max_tokens
"""
import json
import httpx
import asyncio
import logging
import datetime
from pathlib import Path
from typing import List, Dict, AsyncGenerator, Optional

logger = logging.getLogger(__name__)

_VERIFY_DIR = Path(__file__).parent.parent / 'logs' / 'llm_payloads'
_VERIFY_DIR.mkdir(exist_ok=True)

_DEFAULT_TIMEOUT = 60
_DEFAULT_MAX_TOKENS = 8000


class LLMClient:
    def __init__(self, config_manager=None):
        self.config_manager = config_manager
        self.model_name = "qwen3.6-flash-2026-04-16"
        self.api_key = ""
        self.base_url = ""
        self._client: Optional[httpx.AsyncClient] = None
        # Token 用量追踪（最后一次请求）
        self.last_usage: Dict = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
        self._refresh_config()

    @staticmethod
    def estimate_prompt_tokens(messages: List[Dict]) -> int:
        """估算消息列表的 token 数（4 chars ≈ 1 token，每则消息加 4 开销）"""
        total_chars = 0
        for msg in messages:
            content = msg.get("content", "")
            if isinstance(content, str):
                total_chars += len(content)
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict):
                        total_chars += len(block.get("text", ""))
        return total_chars // 4 + len(messages) * 4

    def _get_timeout(self) -> int:
        """获取超时配置（秒），默认 60"""
        if self.config_manager:
            try:
                return int(self.config_manager.get("LLM_TIMEOUT", _DEFAULT_TIMEOUT))
            except (ValueError, TypeError):
                return _DEFAULT_TIMEOUT
        return _DEFAULT_TIMEOUT

    def _get_client(self) -> httpx.AsyncClient:
        """获取复用的 httpx 客户端连接池"""
        if self._client is None or self._client.is_closed:
            timeout = self._get_timeout()
            self._client = httpx.AsyncClient(timeout=timeout)
            logger.debug(f"创建新的 httpx 客户端连接池 | 超时: {timeout}s")
        return self._client

    async def close(self):
        """关闭连接池"""
        if self._client and not self._client.is_closed:
            await self._client.aclose()
            self._client = None
            logger.debug("httpx 客户端连接池已关闭")

    def _refresh_config(self):
        """刷新配置"""
        if self.config_manager:
            self.model_name = self.config_manager.get_model_name() or self.model_name
            self.api_key = self.config_manager.get_api_key() or self.api_key
            self.base_url = self.config_manager.get_base_url() or self.base_url

    def _build_request_data(self, messages: List[Dict], stream: bool = True,
                            temperature: float = 0.3, max_tokens: int = None) -> Dict:
        """构建请求数据
        
        Args:
            max_tokens: 最大输出 token 数，None 表示不限制
        """
        data = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "top_p": 0.8,
            "stream": stream
        }
        if max_tokens is not None:
            data["max_tokens"] = max_tokens
        return data

    def _build_headers(self) -> Dict[str, str]:
        """构建请求头"""
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

    async def stream_chat(self, messages: List[Dict], yield_full_text: bool = False,
                          max_tokens: int = _DEFAULT_MAX_TOKENS) -> AsyncGenerator:
        """流式聊天
        
        Args:
            max_tokens: 最大输出 token 数，默认 8000
        """
        self._refresh_config()

        if not self.api_key:
            raise ValueError("API Key 未配置")

        data = self._build_request_data(messages, stream=True, max_tokens=max_tokens)
        headers = self._build_headers()

        logger.debug(f"流式请求 | 模型: {self.model_name} | 消息数: {len(messages)} | max_tokens: {max_tokens}")

        _verify_ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        _verify_path = _VERIFY_DIR / f"{_verify_ts}_verify_stream.json"
        _verify_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')

        accumulated_content = ""
        first_token_ts = None
        stream_start_ts = datetime.datetime.now()
        client = self._get_client()

        async with client.stream(
            "POST",
            self.base_url,
            headers=headers,
            json=data
        ) as response:
            if response.status_code != 200:
                error_body = await response.aread()
                error_text = error_body.decode('utf-8') if error_body else f"HTTP {response.status_code}"
                raise RuntimeError(f"API 请求失败: {error_text}")

            async for chunk_bytes in response.aiter_bytes():
                text = chunk_bytes.decode('utf-8', errors='ignore')

                for line in text.splitlines():
                    line = line.strip()
                    if not line or not line.startswith("data: "):
                        continue

                    payload = line[6:]
                    if payload == "[DONE]":
                        elapsed = (datetime.datetime.now() - stream_start_ts).total_seconds()
                        logger.info(f"流式响应完成 | 总耗时: {elapsed:.1f}s | 总字数: {len(accumulated_content)}")
                        break

                    if first_token_ts is None:
                        first_token_ts = datetime.datetime.now()
                        ttft = (first_token_ts - stream_start_ts).total_seconds()
                        logger.info(f"首 Token 到达 | TTFT: {ttft:.1f}s")

                    try:
                        chunk = json.loads(payload)
                        choices = chunk.get('choices', [])
                        if choices:
                            delta = choices[0].get('delta', {})
                            content = delta.get('content', '')

                            if content:
                                accumulated_content += content
                                if yield_full_text:
                                    yield accumulated_content
                                else:
                                    yield content
                    except json.JSONDecodeError as e:
                        logger.warning(f"JSON 解析失败: {e} | 内容: {payload[:100]}")
                        continue

        logger.debug(f"流式响应完成 | 总内容长度: {len(accumulated_content)}")

    async def chat(self, messages: List[Dict], temperature: float = 0.3,
                   max_tokens: Optional[int] = _DEFAULT_MAX_TOKENS,
                   timeout: Optional[int] = None) -> str:
        """非流式聊天
        
        Args:
            max_tokens: 最大输出 token 数，None 表示不限制，默认 8000
            timeout: 请求超时时间（秒），None 使用默认配置
        """
        self._refresh_config()

        if not self.api_key:
            raise ValueError("API Key 未配置")

        data = self._build_request_data(messages, stream=False, temperature=temperature, max_tokens=max_tokens)
        headers = self._build_headers()

        logger.debug(f"非流式请求 | 模型: {self.model_name} | 消息数: {len(messages)} | max_tokens: {max_tokens}")
        _verify_ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        _verify_path = _VERIFY_DIR / f"{_verify_ts}_verify_chat.json"
        _verify_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')

        request_timeout = timeout if timeout is not None else self._get_timeout()
        use_dedicated_client = timeout is not None and timeout != self._get_timeout()
        client = httpx.AsyncClient(timeout=request_timeout) if use_dedicated_client else self._get_client()
        try:
            response = await client.post(
                self.base_url,
                headers=headers,
                json=data
            )
        finally:
            if use_dedicated_client:
                await client.aclose()

        if response.status_code != 200:
            raise RuntimeError(f"API 请求失败: {response.status_code} | {response.text}")

        result = response.json()
        choices = result.get('choices', [])
        if choices:
            content = choices[0].get('message', {}).get('content', '')

            # 解析 usage 信息
            usage = result.get('usage', {})
            if usage:
                self.last_usage = {
                    "prompt_tokens": usage.get("prompt_tokens", 0),
                    "completion_tokens": usage.get("completion_tokens", 0),
                    "total_tokens": usage.get("total_tokens", 0),
                }
            else:
                # API 未返回 usage 时，用估算值
                prompt_tokens = self.estimate_prompt_tokens(messages)
                completion_tokens = len(content) // 4
                self.last_usage = {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                }

            logger.debug(
                f"非流式响应完成 | 内容长度: {len(content)} | "
                f"usage: {self.last_usage}"
            )
            return content
        else:
            raise RuntimeError("API 响应格式错误")

    async def test_connection(self) -> Dict:
        """测试连接"""
        self._refresh_config()

        try:
            if not self.api_key:
                return {"success": False, "error": "API Key 未配置"}

            messages = [{"role": "user", "content": "你好"}]
            response = await self.chat(messages)

            return {
                "success": True,
                "model": self.model_name,
                "base_url": self.base_url,
                "response_length": len(response)
            }
        except Exception as e:
            return {"success": False, "error": str(e)}