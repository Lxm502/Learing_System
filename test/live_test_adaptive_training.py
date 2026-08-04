"""
自适应训练 Live 集成测试（真实 LLM，非 mock）

验证目标（按优先级）：
  S1 multi-turn 连贯性（本次改造核心）
  S2 线索隔离与逐轮揭示
  S3 判定准确性（verdict 对齐）
  S5 JSON 输出有效性
  （S4 阶段转换耗时过长，本脚本暂不覆盖 5 轮收敛）

运行：python live_test_adaptive_training.py
"""
import asyncio
import json
import sys
import re
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from httpx import AsyncClient, ASGITransport
import main as main_module

app = main_module.app
exercise_session = main_module.exercise_session
from src.response_parser import ResponseParser

response_parser = ResponseParser()


# ──────────────────────────────────────────────────────
# 辅助函数
# ──────────────────────────────────────────────────────

async def read_sse_stream(resp) -> str:
    """读取 SSE 流，返回累积完整 content"""
    full = ""
    async for line in resp.aiter_lines():
        line = line.strip()
        if not line.startswith("data: "):
            continue
        payload = line[6:]
        if payload == "[DONE]":
            break
        try:
            chunk = json.loads(payload)
            if "content" in chunk:
                full = chunk["content"]  # yield_full_text=True，每次是全量
            elif "error" in chunk:
                print(f"  [流错误] {chunk['error']}")
                return full
        except json.JSONDecodeError:
            pass
    return full


async def do_chat(ac, answer: str, round_label: str) -> str:
    """发起一轮 chat，返回完整 LLM 回复"""
    resp = await ac.post("/api/exercise/chat", json={"answer": answer})
    full = await read_sse_stream(resp)
    # 等待后台 save_session_after_stream 推进状态机
    await asyncio.sleep(3.0)
    return full


def extract_training_meta(content: str) -> dict:
    parsed = response_parser.extract_json_from_response(content)
    if isinstance(parsed, dict):
        return parsed.get("training_meta", {}) or {}
    return {}


def extract_session_update(content: str) -> dict:
    parsed = response_parser.extract_json_from_response(content)
    if isinstance(parsed, dict):
        return parsed
    return {}


def strip_json_for_display(content: str) -> str:
    """剥离 JSON 代码块，仅留教学正文，便于审查引导质量"""
    cleaned = re.sub(r"```(?:json)?\s*\{[\s\S]*?\}\s*```", "", content).strip()
    return cleaned or content


def evaluate_json_validity(content: str, round_label: str) -> dict:
    """S5: JSON 有效性校验"""
    result = {"round": round_label, "valid": False, "fields": {}, "issues": []}
    meta = extract_training_meta(content)
    if not meta:
        result["issues"].append("training_meta 缺失或不可解析")
        return result
    result["valid"] = True
    required = ["verdict", "ladder_round", "missing_clues", "missing_concepts", "converged"]
    for f in required:
        if f in meta:
            result["fields"][f] = meta[f]
        else:
            result["valid"] = False
            result["issues"].append(f"缺失字段: {f}")
    return result


# ──────────────────────────────────────────────────────
# 测试场景
# ──────────────────────────────────────────────────────

async def scenario_multi_turn_coherence(ac) -> dict:
    """S1: multi-turn 连贯性 —— 验证 LLM 承接历史脉络、不重复已问问题"""
    print("\n" + "=" * 70)
    print("场景 S1: multi-turn 连贯性验证（核心：本次改造效果）")
    print("=" * 70)

    report = {"scenario": "S1_multi_turn_coherence", "steps": [], "pass": True, "findings": []}

    # start_training（LLM 生成题）
    print("\n[S1.0] 调用 start_training 生成题目...")
    resp = await ac.post("/api/exercise/start", json={"skill_ids": ["business_framing"]})
    exercise = resp.json()
    if not exercise.get("current_exercise_snapshot") and not exercise.get("stem"):
        report["pass"] = False
        report["findings"].append(f"出题失败: {exercise}")
        print(f"  出题失败: {exercise}")
        return report

    snapshot = exercise.get("current_exercise_snapshot", exercise)
    stem = snapshot.get("stem", "")
    clues = snapshot.get("clues", [])
    print(f"  题目: {stem[:120]}...")
    print(f"  线索数: {len(clues)}")
    report["stem"] = stem
    report["clues_count"] = len(clues)

    # R0: 用户表示完全不会
    print("\n[S1.1] R0 用户作答: '我完全没思路，不知道从哪开始'")
    r0 = await do_chat(ac, "我完全没思路，不知道从哪开始", "R0")
    r0_teaching = strip_json_for_display(r0)
    print(f"  R0 引导正文:\n{r0_teaching[:500]}")
    r0_meta = extract_training_meta(r0)
    print(f"  R0 training_meta: {r0_meta}")

    ts = exercise_session.get_training_state()
    print(f"  状态机: round={ts['round']} phase={ts['phase']} recent_turns={len(ts.get('recent_turns',[]))} history_digest={len(ts.get('history_digest',[]))}")
    report["steps"].append({
        "round": "R0", "user_answer": "我完全没思路", "teaching": r0_teaching[:300],
        "meta": r0_meta, "state_round": ts["round"], "state_phase": ts["phase"],
        "recent_turns_count": len(ts.get("recent_turns", [])),
    })

    # R1: 用户给出一个有具体缺陷的思路
    print("\n[S1.2] R1 用户作答: '我想到用对比分析法，但不知道该选什么指标来对比'")
    r1 = await do_chat(ac, "我想到用对比分析法，但不知道该选什么指标来对比", "R1")
    r1_teaching = strip_json_for_display(r1)
    print(f"  R1 引导正文:\n{r1_teaching[:500]}")
    r1_meta = extract_training_meta(r1)
    print(f"  R1 training_meta: {r1_meta}")

    ts = exercise_session.get_training_state()
    print(f"  状态机: round={ts['round']} phase={ts['phase']} recent_turns={len(ts.get('recent_turns',[]))} history_digest={len(ts.get('history_digest',[]))}")
    report["steps"].append({
        "round": "R1", "user_answer": "用对比分析法但不知选什么指标",
        "teaching": r1_teaching[:300], "meta": r1_meta,
        "state_round": ts["round"], "state_phase": ts["phase"],
        "recent_turns_count": len(ts.get("recent_turns", [])),
    })

    # S1 评估点 1: R1 不应重复 R0 的引导问题
    r0_questions = re.findall(r"[?？]", r0_teaching)
    r1_questions = re.findall(r"[?？]", r1_teaching)
    # 简单重复检测：R1 是否复述了 R0 教学正文的核心句
    r0_core = r0_teaching.replace(" ", "").replace("\n", "")[:60]
    r1_core = r1_teaching.replace(" ", "").replace("\n", "")
    if r0_core and r0_core in r1_core:
        report["pass"] = False
        report["findings"].append("R1 复述了 R0 的教学正文（连贯性失败）")
        print("  [FAIL] R1 复述了 R0 教学正文")

    # S1 评估点 2: R1 应承接"对比分析法"这个用户思路（提到对比/指标相关词）
    if "对比" not in r1_teaching and "指标" not in r1_teaching:
        report["findings"].append("R1 未承接用户'对比分析法/指标'思路（可能未读到历史）")
        print("  [WARN] R1 未承接用户对比分析法思路")
    else:
        print("  [OK] R1 承接了用户'对比分析法/指标'思路")

    # S1 评估点 3: messages 应递增（build_messages 在 R1 时应含 R0 历史）
    # 通过 status 接口间接验证 recent_turns
    status_resp = await ac.get("/api/exercise/status")
    status = status_resp.json()
    recent_count = len(status.get("recent_turns", []))
    print(f"  status recent_turns 数: {recent_count}")
    if recent_count < 1:
        report["pass"] = False
        report["findings"].append(f"R1 后 recent_turns 应≥1，实际 {recent_count}")
        print(f"  [FAIL] recent_turns 数异常: {recent_count}")
    else:
        print(f"  [OK] recent_turns 已累积: {recent_count}")

    # R2: 验证 messages 长度 = 6（system + 2对历史 + 当前）
    print("\n[S1.3] R2 用户作答: '我选了日活作为指标，但不知道怎么判断差异是否显著'")
    r2 = await do_chat(ac, "我选了日活作为指标，但不知道怎么判断差异是否显著", "R2")
    r2_teaching = strip_json_for_display(r2)
    print(f"  R2 引导正文:\n{r2_teaching[:500]}")
    r2_meta = extract_training_meta(r2)
    print(f"  R2 training_meta: {r2_meta}")

    ts = exercise_session.get_training_state()
    print(f"  状态机: round={ts['round']} phase={ts['phase']} recent_turns={len(ts.get('recent_turns',[]))} history_digest={len(ts.get('history_digest',[]))}")
    report["steps"].append({
        "round": "R2", "user_answer": "选了日活但不知怎么判断差异显著性",
        "teaching": r2_teaching[:300], "meta": r2_meta,
        "state_round": ts["round"], "state_phase": ts["phase"],
        "recent_turns_count": len(ts.get("recent_turns", [])),
        "history_digest_count": len(ts.get("history_digest", [])),
    })

    # S1 评估点 4: R2 是第3次推进，R0 应溢出到 history_digest
    # recent_turns=2（R1,R2），history_digest=1（R0 摘要）—— 滑窗正确
    if len(ts.get("recent_turns", [])) == 2 and len(ts.get("history_digest", [])) == 1:
        print("  [OK] recent_turns=2, history_digest=1（滑窗正确，R0 已溢出到摘要）")
    else:
        report["pass"] = False
        report["findings"].append(
            f"R2 后滑窗异常: recent_turns={len(ts.get('recent_turns',[]))} history_digest={len(ts.get('history_digest',[]))} (期望 2/1)"
        )
        print(f"  [FAIL] 滑窗异常")

    # S1 评估点 5: R2 应承接"日活/差异显著性"思路（不重复 R0 的"从哪开始"）
    if "显著" in r2_teaching or "差异" in r2_teaching or "日活" in r2_teaching:
        print("  [OK] R2 承接了用户'日活/差异显著性'思路")
    else:
        report["findings"].append("R2 未承接用户'日活/差异显著性'思路")
        print("  [WARN] R2 未承接用户最新思路")

    return report


async def scenario_judgment_and_json(ac) -> dict:
    """S3+S5: 判定准确性与 JSON 有效性"""
    print("\n" + "=" * 70)
    print("场景 S3+S5: 判定准确性与 JSON 有效性")
    print("=" * 70)

    report = {"scenario": "S3S5_judgment_json", "steps": [], "pass": True, "findings": []}

    # 重新出题
    print("\n[S3.0] 调用 next_exercise 换新题...")
    resp = await ac.post("/api/exercise/next")
    exercise = resp.json()
    snapshot = exercise.get("current_exercise_snapshot", exercise)
    stem = snapshot.get("stem", "")
    print(f"  新题目: {stem[:120]}...")
    report["stem"] = stem

    # R0: 故意给一个完全错误的作答
    print("\n[S3.1] R0 用户作答（故意错误）: '直接把所有数据加起来除以个数就行了'")
    r0 = await do_chat(ac, "直接把所有数据加起来除以个数就行了", "R0")
    r0_meta = extract_training_meta(r0)
    r0_teaching = strip_json_for_display(r0)
    print(f"  R0 引导正文:\n{r0_teaching[:400]}")
    print(f"  R0 training_meta: {r0_meta}")

    # S3 评估: verdict 应为 wrong 或 partial（不应为 correct）
    verdict = r0_meta.get("verdict", "")
    if verdict in ("wrong", "partial"):
        print(f"  [OK] verdict={verdict}（与错误作答对齐）")
    elif verdict == "correct":
        report["pass"] = False
        report["findings"].append("R0 错误作答却被判 correct（判定失败）")
        print("  [FAIL] 错误作答被判 correct")
    else:
        report["findings"].append(f"R0 verdict 异常: {verdict}")
        print(f"  [WARN] verdict={verdict}")

    # S5 评估: JSON 有效性
    json_check = evaluate_json_validity(r0, "R0")
    report["steps"].append({"round": "R0", "meta": r0_meta, "json_check": json_check})
    if json_check["valid"]:
        print(f"  [OK] JSON 有效，字段齐全: {list(json_check['fields'].keys())}")
    else:
        report["pass"] = False
        report["findings"].append(f"R0 JSON 无效: {json_check['issues']}")
        print(f"  [FAIL] JSON 无效: {json_check['issues']}")

    # S3 评估: missing_clues 应非空（错误作答应有遗漏线索）
    if r0_meta.get("missing_clues"):
        print(f"  [OK] missing_clues 非空: {r0_meta['missing_clues']}")
    else:
        report["findings"].append("R0 错误作答但 missing_clues 为空")
        print("  [WARN] missing_clues 为空")

    return report


async def scenario_clue_isolation(ac) -> dict:
    """S2: 线索隔离审计"""
    print("\n" + "=" * 70)
    print("场景 S2: 线索隔离审计（依赖训练日志告警）")
    print("=" * 70)

    report = {"scenario": "S2_clue_isolation", "pass": True, "findings": []}

    # 本场景已在前两个场景的多轮对话中产生回复，检查日志是否有泄漏告警
    log_file = Path(__file__).parent / "logs" / f"app_{__import__('datetime').datetime.now().strftime('%Y-%m-%d')}.log"
    if log_file.exists():
        log_content = log_file.read_text(encoding="utf-8", errors="ignore")
        # 查找本次测试期间的线索隔离告警
        leak_warnings = [line for line in log_content.splitlines()
                         if "线索隔离审计告警" in line]
        if leak_warnings:
            report["pass"] = False
            report["findings"] = leak_warnings
            print(f"  [FAIL] 发现 {len(leak_warnings)} 条线索泄漏告警:")
            for w in leak_warnings:
                print(f"    {w}")
        else:
            print("  [OK] 无线索隔离审计告警（LLM 未泄漏未揭示线索）")
    else:
        report["findings"].append("日志文件不存在，无法验证线索隔离")
        print("  [WARN] 日志文件不存在")

    return report


# ──────────────────────────────────────────────────────
# 主流程
# ──────────────────────────────────────────────────────

async def main():
    print("=" * 70)
    print("自适应训练 Live 集成测试（真实 LLM: qwen3.7-max）")
    print("=" * 70)

    reports = []

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test", timeout=300) as ac:
        # S1: multi-turn 连贯性
        try:
            r1 = await scenario_multi_turn_coherence(ac)
            reports.append(r1)
        except Exception as e:
            reports.append({"scenario": "S1", "pass": False, "findings": [f"异常: {type(e).__name__}: {e}"]})
            print(f"\n[S1 异常] {type(e).__name__}: {e}")

        # S3+S5: 判定准确性与 JSON
        try:
            r3 = await scenario_judgment_and_json(ac)
            reports.append(r3)
        except Exception as e:
            reports.append({"scenario": "S3S5", "pass": False, "findings": [f"异常: {type(e).__name__}: {e}"]})
            print(f"\n[S3S5 异常] {type(e).__name__}: {e}")

        # S2: 线索隔离（日志审查）
        try:
            r2 = await scenario_clue_isolation(ac)
            reports.append(r2)
        except Exception as e:
            reports.append({"scenario": "S2", "pass": False, "findings": [f"异常: {type(e).__name__}: {e}"]})

    # 清理 training_state
    try:
        exercise_session.clear_training_state()
        print("\n[清理] training_state 已清除")
    except Exception as e:
        print(f"\n[清理] 清除 training_state 失败: {e}")

    # 汇总报告
    print("\n" + "=" * 70)
    print("测试结果汇总")
    print("=" * 70)
    all_pass = True
    for r in reports:
        status = "PASS" if r.get("pass") else "FAIL"
        if not r.get("pass"):
            all_pass = False
        print(f"\n[{status}] {r['scenario']}")
        for f in r.get("findings", []):
            print(f"  - {f}")

    print("\n" + "=" * 70)
    print(f"总体结论: {'全部通过' if all_pass else '存在失败项，详见上方'}")
    print("=" * 70)

    # 保存详细报告
    report_file = Path(__file__).parent / "live_test_report.json"
    report_file.write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n详细报告已保存: {report_file}")


if __name__ == "__main__":
    asyncio.run(main())
