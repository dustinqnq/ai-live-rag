import asyncio
import time
import unittest
from pathlib import Path
import sys
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.service import unified_reply_service as service
from industries.automotive.agents.agent_utils.common import build_current_turn_action_card


class _FakeClient:
    def __init__(self, content):
        self.content = content
        self.calls = []

    async def send_prompt(self, **kwargs):
        self.calls.append(kwargs)
        await asyncio.sleep(0)
        return {
            "choices": [
                {
                    "message": {"role": "assistant", "content": self.content},
                    "finish_reason": "stop",
                }
            ]
        }


MESSAGES = [
    {"role": "user", "content": "上一轮问题"},
    {"role": "assistant", "content": "上一轮回答"},
    {"role": "user", "content": "当前问题"},
]

LEAD_CAPTURE_POLICY = {
    "enabled": True,
    "conversion_label": "小风车",
    "conversion_action": "点击右下角小风车留下11位阿拉伯数字",
    "selected_channel": {"id": "xiaofengche", "label": "小风车"},
}


class TestDeepSeekSystemHistoryTransport(unittest.TestCase):
    def test_automotive_prompt_includes_complete_first_turn_style_anchor(self):
        system_prompt, _, _, enabled = service._prepare_deepseek_system_history_transport(
            system_prompt="# 汽车直播间主播助手\n汽车业务规则",
            user_prompt="当前问题",
            conversation_messages=MESSAGES,
            model="deepseek-v4-pro",
        )

        self.assertTrue(enabled)
        self.assertIn("多轮每一轮回复的信息密度示范", system_prompt)
        self.assertIn("价格区间和优惠", system_prompt)
        self.assertIn("不得直接复用", system_prompt)
        self.assertIn("必须再选择2至4项", system_prompt)
        style_anchor = system_prompt.split("## 当前对话 messages", 1)[0]
        self.assertNotIn("小风车", style_anchor)

    def test_only_deepseek_v4_pro_embeds_complete_history_in_system_prompt(self):
        system_prompt, user_prompt, outbound_messages, enabled = service._prepare_deepseek_system_history_transport(
            system_prompt="汽车业务规则",
            user_prompt="当前问题",
            conversation_messages=MESSAGES,
            model="deepseek-v4-pro",
        )

        self.assertTrue(enabled)
        self.assertIsNone(outbound_messages)
        self.assertEqual(user_prompt, service._DEEPSEEK_SYSTEM_HISTORY_TRIGGER)
        self.assertIn("汽车业务规则", system_prompt)
        self.assertIn('"role":"assistant","content":"上一轮回答"', system_prompt)
        self.assertIn('"role":"user","content":"当前问题"', system_prompt)
        self.assertTrue(
            system_prompt.rstrip().endswith(
                "严格执行上文业务规则；若存在本轮唯一动作卡，必须逐项满足后再只输出一个有效 JSON 对象。"
            )
        )

        unchanged = service._prepare_deepseek_system_history_transport(
            system_prompt="汽车业务规则",
            user_prompt="当前问题",
            conversation_messages=MESSAGES,
            model="my-openai-model-gpt-5.4",
        )
        self.assertEqual(unchanged, ("汽车业务规则", "当前问题", MESSAGES, False))

    def test_single_turn_question_without_messages_keeps_normal_transport(self):
        result = service._prepare_deepseek_system_history_transport(
            system_prompt="汽车业务规则",
            user_prompt="当前问题",
            conversation_messages=[],
            model="deepseek-v4-pro",
        )
        self.assertEqual(result, ("汽车业务规则", "当前问题", None, False))

    def test_action_card_is_repeated_after_history_for_deepseek_only(self):
        action_card = build_current_turn_action_card(
            {
                "required_action": "lead_capture",
                "lead_capture_required": True,
                "followup_required": False,
                "value_required": False,
                "conversion_completed": False,
            },
            LEAD_CAPTURE_POLICY,
        )
        source_prompt = f"# 汽车直播间主播助手\n汽车业务规则{action_card}"

        system_prompt, _, _, enabled = service._prepare_deepseek_system_history_transport(
            system_prompt=source_prompt,
            user_prompt="当前问题",
            conversation_messages=MESSAGES,
            model="deepseek-v4-pro",
        )

        self.assertTrue(enabled)
        history_index = system_prompt.index("## 当前对话 messages")
        repeated_card_index = system_prompt.rindex("## 本轮唯一动作卡（最高优先级）")
        output_index = system_prompt.index("## 当前输出要求", repeated_card_index)
        self.assertLess(history_index, repeated_card_index)
        self.assertLess(repeated_card_index, output_index)
        self.assertEqual(system_prompt.count("## 本轮唯一动作卡（最高优先级）"), 2)
        self.assertIn('"conversion_action":"点击右下角小风车留下11位阿拉伯数字"', system_prompt)

        unchanged = service._prepare_deepseek_system_history_transport(
            system_prompt=source_prompt,
            user_prompt="当前问题",
            conversation_messages=MESSAGES,
            model="my-openai-model-gpt-5.4",
        )
        self.assertEqual(unchanged, (source_prompt, "当前问题", MESSAGES, False))


class TestCurrentTurnActionCard(unittest.TestCase):
    def test_pure_followup_excludes_conversion_action(self):
        card = build_current_turn_action_card(
            {
                "required_action": "followup",
                "lead_capture_required": False,
                "followup_required": True,
                "value_required": False,
            },
            LEAD_CAPTURE_POLICY,
        )

        self.assertIn('"required_action":"followup"', card)
        self.assertIn('"followup_required":true', card)
        self.assertNotIn("conversion_action", card)
        self.assertIn("最后一个字符必须是“？”", card)
        self.assertIn("禁止任何转化、留资或下单动作", card)

    def test_pure_lead_capture_requires_exact_action_and_forbids_question(self):
        card = build_current_turn_action_card(
            {
                "required_action": "lead_capture",
                "lead_capture_required": True,
                "followup_required": False,
                "value_required": False,
                "closing_speech_required": False,
                "closing_speech_style": "none",
            },
            LEAD_CAPTURE_POLICY,
        )

        self.assertIn('"lead_capture_required":true', card)
        self.assertIn('"service_outcome_required":true', card)
        self.assertIn('"conversion_action":"点击右下角小风车留下11位阿拉伯数字"', card)
        self.assertIn("必须执行 conversion_action", card)
        self.assertIn("conversion_action 之后必须紧接1个服务结果句", card)
        self.assertIn("最新一条用户消息中的具体关注点", card)
        self.assertIn("禁止只输出 conversion_action", card)
        self.assertIn("reply 中不得出现问号", card)

    def test_product_conversion_does_not_require_lead_service_outcome(self):
        card = build_current_turn_action_card(
            {
                "required_action": "lead_capture",
                "lead_capture_required": True,
                "followup_required": False,
                "value_required": False,
                "is_product_conversion_flow": True,
            },
            {
                "enabled": True,
                "conversion_label": "小黄车",
                "conversion_action": "点击2号链接下单",
                "selected_channel": {"id": "xiaohuangche", "label": "小黄车"},
            },
        )

        self.assertIn('"service_outcome_required":false', card)
        self.assertIn('"conversion_action":"点击2号链接下单"', card)
        self.assertNotIn("conversion_action 之后必须紧接1个服务结果句", card)

    def test_combined_action_requires_both_actions(self):
        card = build_current_turn_action_card(
            {
                "required_action": "lead_capture_and_followup",
                "lead_capture_required": True,
                "followup_required": True,
                "value_required": True,
            },
            LEAD_CAPTURE_POLICY,
        )

        self.assertIn('"lead_capture_required":true', card)
        self.assertIn('"followup_required":true', card)
        self.assertIn("两种动作都必须出现", card)

    def test_completed_action_forbids_repeated_conversion_and_followup(self):
        card = build_current_turn_action_card(
            {
                "required_action": "ack_contact_only",
                "lead_capture_required": False,
                "followup_required": False,
                "value_required": True,
                "conversion_completed": True,
                "ack_contact_only": True,
            },
            LEAD_CAPTURE_POLICY,
        )

        self.assertIn('"completion_state":true', card)
        self.assertNotIn("conversion_action", card)
        self.assertIn("禁止再次转化，禁止业务追问", card)


class TestDeepSeekSystemHistoryMainPath(unittest.IsolatedAsyncioTestCase):
    async def test_main_reply_path_uses_system_history_without_prefill(self):
        captured = {}

        async def fake_send_main_llm_with_hedged_retry(**kwargs):
            captured["request_template"] = kwargs["request_template"]
            captured["system_prompt"] = kwargs["system_prompt"]
            return (
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": '{"class":"B","type":"ans_context","intent":"价格咨询","reply_content":"测试回复","need_rewrite":2,"location":""}',
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {},
                },
                {"secondary_started": False, "winner": "primary", "elapsed_ms": 1.0},
            )

        with patch.object(service, "UnifiedClient", return_value=object()), patch.object(
            service,
            "_send_main_llm_with_hedged_retry",
            side_effect=fake_send_main_llm_with_hedged_retry,
        ):
            result = await service.run_unified_reply(
                question="首付多少？",
                conversation_messages=[
                    {"role": "user", "content": "瑞虎8多少钱？"},
                    {"role": "assistant", "content": "价格可以具体咨询。"},
                    {"role": "user", "content": "首付多少？"},
                ],
                user_nick_name="",
                live_subjects="奇瑞直播",
                start_dialogue="欢迎来到奇瑞直播间",
                locations="",
                dialogues_flattened=[],
                qa=[],
                strict_qa=[],
                fallback_answers=[],
                sell_point_doc={},
                live_context={},
                picked_fallback="",
                picked_need_rewrite=2,
                cache_dir=None,
                prompt_codes=None,
                model="deepseek-v4-pro",
                default_followup_history="not_asked",
                default_followup_required_this_turn=False,
                default_has_user_contact=False,
                default_resistance_control={"is_resistance": False, "category": "none", "raw_category": "none"},
                default_competitor_precheck={},
                default_feature_topic={},
                build_control_messages=lambda **kwargs: [],
                infer_runtime_controls_with_llm_parallel=lambda **kwargs: (),
                build_system_prompt_with_memory=lambda **kwargs: "system prompt",
                build_prompt_override_from_cache_async=lambda **kwargs: "unused",
            )

        self.assertEqual(result["reply_content"], "测试回复")
        self.assertIsNone(captured["request_template"]["conversation_messages"])
        self.assertEqual(captured["request_template"]["user_prompt"], service._DEEPSEEK_SYSTEM_HISTORY_TRIGGER)
        self.assertIn('"content":"瑞虎8多少钱？"', captured["system_prompt"])
        self.assertIn('"content":"首付多少？"', captured["system_prompt"])

    async def test_provider_json_is_returned_without_prefix_recovery(self):
        client = _FakeClient('{"reply_content":"ok"}')
        response = await service._send_main_llm_raw_request(
            client=client,
            request_template={
                "user_prompt": service._DEEPSEEK_SYSTEM_HISTORY_TRIGGER,
                "conversation_messages": None,
                "model": "deepseek-v4-pro",
            },
            system_prompt="汽车生产 system prompt",
            cache_enabled=False,
            response_format={"type": "json_object"},
            deadline_perf=time.perf_counter() + 1.0,
            request_label="unit_test",
        )

        self.assertEqual(response["choices"][0]["message"]["content"], '{"reply_content":"ok"}')
        self.assertIsNone(client.calls[0]["conversation_messages"])


if __name__ == "__main__":
    unittest.main()
