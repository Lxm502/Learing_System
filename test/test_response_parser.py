"""
ResponseParser 测试

覆盖范围：
  1. JSON 提取（代码块 / 裸 JSON / 无 JSON / 格式异常）
  2. 进度数据提取（正常 / 边界 / 缺失 / 无效字段）
  3. 技能评分提取（核心技能 / 子技能 / 边界钳制）
  4. session_update 包装处理
  5. 空数据构建
  6. LLM 响应异常场景（多代码块 / 嵌套JSON / 中文JSON / 不完整JSON）
"""
import json
import pytest


class TestResponseParser:
    def test_extract_json_from_code_block(self, response_parser):
        response = """好的，这是更新：
```json
{"stage": "入门", "skill_scores": {"syntax": 50}}
```
继续加油！"""
        result = response_parser.extract_json_from_response(response)
        assert result is not None
        assert result['stage'] == '入门'
        assert result['skill_scores']['syntax'] == 50

    def test_extract_json_without_code_block(self, response_parser):
        response = '{"stage": "进阶", "skill_scores": {"oop": 70}}'
        result = response_parser.extract_json_from_response(response)
        assert result is not None
        assert result['stage'] == '进阶'

    def test_extract_json_no_json(self, response_parser):
        response = "这是一个普通回复，没有JSON数据"
        result = response_parser.extract_json_from_response(response)
        assert result is None

    def test_extract_json_malformed(self, response_parser):
        response = """```json
{"stage": "新手", "skill_scores": {"syntax": 50,}}
```"""
        result = response_parser.extract_json_from_response(response)
        assert result is not None
        assert result['stage'] == '新手'

    def test_extract_progress_full(self, response_parser, sample_skills_config):
        response = """学习得很好！
```json
{
    "stage": "入门",
    "training": "学习了变量和循环",
    "errors": ["缩进错误"],
    "suggestions": ["继续练习"],
    "skill_scores": {"syntax": 60, "oop": 30},
    "sub_skill_scores": {"基础语法": {"variables": 70, "loops": 50}}
}
```"""
        result = response_parser.extract_progress(response, sample_skills_config)
        assert result['current_stage'] == '入门'
        assert result['training'] == '学习了变量和循环'
        assert result['errors'] == ['缩进错误']
        assert result['suggestions'] == ['继续练习']
        assert result['skill_scores']['syntax'] == 60
        assert result['skill_scores']['oop'] == 30
        assert result['sub_skill_scores']['基础语法']['variables'] == 70

    def test_extract_progress_clamping(self, response_parser, sample_skills_config):
        response = """```json
{"skill_scores": {"syntax": 150, "oop": -10}}
```"""
        result = response_parser.extract_progress(response, sample_skills_config)
        assert result['skill_scores']['syntax'] == 100
        assert result['skill_scores']['oop'] == 0

    def test_extract_progress_invalid_skill(self, response_parser, sample_skills_config):
        response = """```json
{"skill_scores": {"invalid_skill": 80, "syntax": 40}}
```"""
        result = response_parser.extract_progress(response, sample_skills_config)
        assert 'invalid_skill' not in result['skill_scores']
        assert result['skill_scores']['syntax'] == 40

    def test_extract_progress_no_json(self, response_parser, sample_skills_config):
        response = "这是一个没有JSON的回复"
        result = response_parser.extract_progress(response, sample_skills_config)
        assert result['current_stage'] == '完全新手'
        assert result['errors'] == []
        assert result['suggestions'] == []

    def test_extract_session_update(self, response_parser):
        parsed = {
            'stage': '进阶',
            'training': '面向对象编程',
            'errors': ['理解继承'],
            'suggestions': ['练习继承和多态']
        }
        result = response_parser._extract_session_update(parsed)
        assert result['current_stage'] == '进阶'
        assert result['training'] == '面向对象编程'
        assert result['errors'] == ['理解继承']
        assert result['suggestions'] == ['练习继承和多态']

    def test_build_empty_progress(self, response_parser, sample_skills_config):
        result = response_parser._build_empty_progress(sample_skills_config)
        assert result['current_stage'] == '完全新手'
        assert result['training'] == ''
        assert result['errors'] == []
        assert result['suggestions'] == []
        assert result['skill_scores']['syntax'] == 0


# =====================================================================
# 扩展测试：LLM 返回内容解析的边缘场景
# =====================================================================

class TestResponseParserExtended:
    """LLM 响应解析扩展测试"""

    # ── JSON 提取增强 ──────────────────────────────────

    def test_extract_json_multiple_code_blocks(self, response_parser):
        """测试多个代码块时提取第一个有效JSON"""
        response = """先看这个：
```json
{"stage": "入门"}
```
再看这个：
```json
{"stage": "进阶"}
```"""
        result = response_parser.extract_json_from_response(response)
        assert result is not None
        assert result['stage'] == '入门'

    def test_extract_json_code_block_without_lang(self, response_parser):
        """测试不含 json 标记的代码块"""
        response = """```
{"stage": "进阶", "skill_scores": {"syntax": 80}}
```"""
        result = response_parser.extract_json_from_response(response)
        assert result is not None
        assert result['stage'] == '进阶'

    def test_extract_json_nested_objects(self, response_parser):
        """测试嵌套对象"""
        response = '{"phase": "入门", "details": {"progress": 50, "errors": ["缩进"]}}'
        result = response_parser.extract_json_from_response(response)
        assert result is not None
        assert result['details']['progress'] == 50

    def test_extract_json_with_unicode(self, response_parser):
        """测试含中文和特殊字符的JSON"""
        response = '{"stage": "入门", "note": "继续加油🎉"}'
        result = response_parser.extract_json_from_response(response)
        assert result is not None
        assert result['stage'] == '入门'

    def test_extract_json_multiline_text_values(self, response_parser):
        """测试含多行文本的JSON"""
        response = """```json
{
    "stage": "进阶",
    "note": "第一行内容
第二行内容
第三行内容"
}
```"""
        result = response_parser.extract_json_from_response(response)
        assert result is not None
        assert result['stage'] == '进阶'

    def test_extract_json_trailing_commas(self, response_parser):
        """测试尾部多逗号"""
        response = """```json
{
    "stage": "入门",
    "scores": {"syntax": 50,},
    "errors": [],
}
```"""
        result = response_parser.extract_json_from_response(response)
        assert result is not None
        assert result['stage'] == '入门'

    def test_extract_json_extremely_nested(self, response_parser):
        """测试深度嵌套JSON"""
        response = """```json
{
    "level1": {
        "level2": {
            "level3": {
                "value": "deep"
            }
        }
    }
}
```"""
        result = response_parser.extract_json_from_response(response)
        assert result is not None
        assert result['level1']['level2']['level3']['value'] == 'deep'

    def test_extract_json_not_at_start(self, response_parser):
        """测试JSON出现在文本中间"""
        response = "好的，接下来请看JSON：{\"stage\": \"入门\"}，这就是结果。"
        result = response_parser.extract_json_from_response(response)
        assert result is not None
        assert result['stage'] == '入门'

    # ── 进度提取增强 ──────────────────────────────────

    def test_extract_progress_with_session_update_wrapper(self, response_parser, sample_skills_config):
        """测试 session_update 包装"""
        response = """```json
{
    "session_update": {
        "stage": "入门",
        "training": "学习变量",
        "skill_scores": {"syntax": 40}
    }
}
```"""
        result = response_parser.extract_progress(response, sample_skills_config)
        assert result['current_stage'] == '入门'
        assert result['training'] == '学习变量'
        assert result['skill_scores']['syntax'] == 40

    def test_extract_progress_phase_fallback_to_stage(self, response_parser, sample_skills_config):
        """测试 phase 字段兼容"""
        response = """```json
{"phase": "入门", "skill_scores": {"syntax": 30}}
```"""
        result = response_parser.extract_progress(response, sample_skills_config)
        assert result['current_stage'] == '入门'

    def test_extract_progress_with_next_steps(self, response_parser, sample_skills_config):
        """测试 next_steps 字段"""
        response = """```json
{
    "stage": "入门",
    "next_steps": ["练习循环", "学习函数"],
    "skill_scores": {}
}
```"""
        result = response_parser.extract_progress(response, sample_skills_config)
        assert result['suggestions'] == ["练习循环", "学习函数"]

    def test_extract_progress_with_learning_records(self, response_parser, sample_skills_config):
        """测试学习记录提取"""
        response = """```json
{
    "stage": "入门",
    "learning_records": ["完成了变量练习", "开始学习循环"],
    "skill_scores": {}
}
```"""
        result = response_parser.extract_progress(response, sample_skills_config)
        assert len(result['learning_records']) == 2
        assert "完成了变量练习" in result['learning_records']

    def test_extract_progress_phase_note(self, response_parser, sample_skills_config):
        """测试阶段备注"""
        response = """```json
{
    "stage": "入门",
    "phase_note": "用户掌握基础概念，可以进入下一阶段",
    "skill_scores": {}
}
```"""
        result = response_parser.extract_progress(response, sample_skills_config)
        assert "用户掌握基础概念" in result['phase_note']

    # ── 技能评分提取增强 ──────────────────────────────

    def test_extract_skill_scores_empty(self, response_parser, sample_skills_config):
        """测试空评分"""
        result = response_parser._extract_skill_scores({}, sample_skills_config)
        assert result == {}

    def test_extract_skill_scores_partial(self, response_parser, sample_skills_config):
        """测试部分技能评分"""
        session = {"skill_scores": {"syntax": 50}}
        result = response_parser._extract_skill_scores(session, sample_skills_config)
        assert result['syntax'] == 50
        # oop 未提供，不应出现
        assert 'oop' not in result

    def test_extract_skill_scores_string_values(self, response_parser, sample_skills_config):
        """测试字符串数字评分"""
        session = {"skill_scores": {"syntax": "75", "oop": "30"}}
        result = response_parser._extract_skill_scores(session, sample_skills_config)
        assert result['syntax'] == 75
        assert result['oop'] == 30

    def test_extract_skill_scores_float_values(self, response_parser, sample_skills_config):
        """测试浮点数评分"""
        session = {"skill_scores": {"syntax": 85.5, "oop": 42.7}}
        result = response_parser._extract_skill_scores(session, sample_skills_config)
        assert result['syntax'] == 85
        assert result['oop'] == 42

    def test_extract_skill_scores_analysis_format(self, response_parser, sample_skills_config):
        """测试 analysis_sub_skills 格式的评分"""
        session = {
            "analysis_sub_skills": {
                "基础语法": {
                    "variables": 70,
                    "loops": 50
                }
            }
        }
        result = response_parser._extract_sub_skill_scores(session, sample_skills_config)
        assert result['基础语法']['variables'] == 70
        assert result['基础语法']['loops'] == 50

    def test_extract_sub_skill_scores_invalid_category(self, response_parser, sample_skills_config):
        """测试无效分类名"""
        session = {
            "sub_skill_scores": {
                "不存在分类": {"skill1": 80}
            }
        }
        result = response_parser._extract_sub_skill_scores(session, sample_skills_config)
        assert "不存在分类" not in result

    # ── 边界与异常场景 ────────────────────────────────

    def test_extract_progress_empty_string(self, response_parser, sample_skills_config):
        """测试空字符串"""
        result = response_parser.extract_progress("", sample_skills_config)
        assert result['current_stage'] == '完全新手'

    def test_extract_progress_only_whitespace(self, response_parser, sample_skills_config):
        """测试纯空白字符"""
        result = response_parser.extract_progress("   \n\n  ", sample_skills_config)
        assert result['current_stage'] == '完全新手'

    def test_extract_progress_json_with_extra_fields(self, response_parser, sample_skills_config):
        """测试包含额外字段的JSON"""
        response = """```json
{
    "stage": "入门",
    "skill_scores": {"syntax": 50},
    "extra_field_1": "some_value",
    "extra_field_2": 123,
    "extra_nested": {"a": {"b": "c"}},
    "useless_array": [1, 2, 3]
}
```"""
        result = response_parser.extract_progress(response, sample_skills_config)
        assert result['current_stage'] == '入门'
        assert result['skill_scores']['syntax'] == 50
        # 额外字段被忽略，不应报错

    def test_extract_json_no_curly_braces(self, response_parser):
        """测试无花括号的数组JSON"""
        response = "```json\n[1, 2, 3]\n```"
        result = response_parser.extract_json_from_response(response)
        # extract_json_str 提取到 "[1, 2, 3]"，json.loads 解析为 list
        # 由于不是 dict，直接返回 list，这里只确认方法不抛出异常
        assert result is not None
        assert isinstance(result, list)

    def test_extract_progress_clamping_negative_string(self, response_parser, sample_skills_config):
        """测试负数评分字符串"""
        response = """```json
{"skill_scores": {"syntax": "-5"}}
```"""
        result = response_parser.extract_progress(response, sample_skills_config)
        assert result['skill_scores']['syntax'] == 0

    def test_extract_progress_clamping_overflow_string(self, response_parser, sample_skills_config):
        """测试溢出评分字符串"""
        response = """```json
{"skill_scores": {"syntax": "200"}}
```"""
        result = response_parser.extract_progress(response, sample_skills_config)
        assert result['skill_scores']['syntax'] == 100

    # ── _extract_session_update 增强 ──────────────────

    def test_extract_session_update_with_phase(self, response_parser):
        """测试 phase 作为阶段字段"""
        parsed = {"phase": "入门", "training": "test"}
        result = response_parser._extract_session_update(parsed)
        assert result['current_stage'] == '入门'

    def test_extract_session_update_empty(self, response_parser):
        """测试空数据"""
        result = response_parser._extract_session_update({})
        # phase/stage 都不存在时，默认返回 '完全新手'
        assert result['current_stage'] == '完全新手'
        assert result['training'] == ''

    def test_extract_session_update_with_none_values(self, response_parser):
        """测试 None 值"""
        parsed = {"stage": None, "training": None, "errors": None, "suggestions": None}
        result = response_parser._extract_session_update(parsed)
        # stage 存在但为 None，返回 None
        assert result['current_stage'] is None
        # training 存在但为 None，返回 None（而非默认 ''）
        assert result['training'] is None
        # errors 存在但为 None，返回 None（而非默认 []）
        assert result['errors'] is None
        # suggestions 存在但为 None，返回 None（而非默认 []）
        assert result['suggestions'] is None
