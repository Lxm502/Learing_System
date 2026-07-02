"""
Prompt模板加载器
- 从prompts/目录加载系统级prompt模板
- 支持模板变量替换（使用{variable_name}占位符）
"""
import re
import logging
from pathlib import Path
from typing import Dict, Optional

logger = logging.getLogger(__name__)


class PromptLoader:
    _instance = None
    _templates: Dict[str, str] = {}

    def __init__(self, base_dir: Path):
        self.prompts_dir = base_dir / 'prompts'
        if not self.prompts_dir.exists():
            logger.warning(f"prompts目录不存在: {self.prompts_dir}")
            self.prompts_dir = Path(__file__).parent.parent / 'prompts'

    @classmethod
    def get_instance(cls, base_dir: Path = None):
        if cls._instance is None:
            if base_dir is None:
                raise ValueError("首次创建PromptLoader实例需要提供base_dir")
            cls._instance = cls(base_dir)
        return cls._instance

    def load(self, name: str, variables: Dict[str, str] = None) -> str:
        """加载prompt模板，可选进行变量替换"""
        if name not in self._templates:
            file_path = self.prompts_dir / f'{name}.txt'
            if not file_path.exists():
                raise FileNotFoundError(f"Prompt模板不存在: {file_path}")
            self._templates[name] = file_path.read_text(encoding='utf-8')

        template = self._templates[name]
        if variables:
            try:
                return self._safe_format(template, variables)
            except KeyError as e:
                logger.warning(f"Prompt变量替换失败: {e}")
                return template
        return template

    @staticmethod
    def _safe_format(template: str, variables: Dict[str, str]) -> str:
        """安全的变量替换：只替换明确提供的变量，忽略其他占位符"""
        result = template
        for key, value in variables.items():
            result = result.replace('{' + key + '}', str(value))
        return result

    def reload(self, name: str = None):
        """重新加载prompt模板（热更新支持）"""
        if name and name in self._templates:
            del self._templates[name]
        elif name is None:
            self._templates.clear()