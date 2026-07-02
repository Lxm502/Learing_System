"""
清理 src/llm_client.py 中临时添加的 verify 调试代码
- 删除 _VERIFY_DIR、_verify_ts、_verify_path 及相关 import
- 不影响其他代码

用法: python cleanup_verify.py
"""
from pathlib import Path

LLM_CLIENT = Path(__file__).parent / "src" / "llm_client.py"

REMOVE_KEYWORDS = (
    "_VERIFY_DIR",
    "_verify_ts",
    "_verify_path",
    "import datetime",
    "from pathlib import Path",
)

original = LLM_CLIENT.read_text(encoding="utf-8").splitlines()
cleaned = [line for line in original if not any(k in line for k in REMOVE_KEYWORDS)]

LLM_CLIENT.write_text("\n".join(cleaned) + "\n", encoding="utf-8")

removed = len(original) - len(cleaned)
print(f"清理完成 -> {LLM_CLIENT}")
print(f"已删除 {removed} 行，剩余 [VERIFY] 标记: {sum(1 for l in cleaned if '[VERIFY]' in l)}")
