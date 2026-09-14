import asyncio
import pathlib
import sys


ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from industries.automotive.agents.agent_utils import controls
from industries.automotive.agents.agent_utils import prompts
from industries.automotive.agents.agent_utils import prompts_no_location
from industries.automotive.agents.agent_utils import prompts_no_location_xfz
from industries.automotive.agents.agent_utils import prompts_xfz


SELL_POINT_DOC = {
    "result": {
        "瑞虎8": {
            "品牌背书": {
                "品牌资历与厂家身份": ["奇瑞是主机厂品牌，官方直播间权益以门店核销为准。"]
            }
        }
    }
}

async def _infer_competitor_precheck(
    monkeypatch,
    *,
    latest_user_text,
    raw_payload,
    live_subjects="奇瑞瑞虎8",
):
    async def fake_invoke_control_model(**kwargs):
        assert kwargs["control_name"] == "competitor_precheck"
        return kwargs["parser"](raw_payload), 12.0

    monkeypatch.setattr(controls, "_invoke_control_model", fake_invoke_control_model)
    return await controls.infer_competitor_precheck_with_llm(
        client=object(),
        messages=[{"role": "user", "content": latest_user_text}],
        live_subjects=live_subjects,
        sell_point_doc=SELL_POINT_DOC,
    )


def test_generic_brand_challenge_resets_competitor_precheck(monkeypatch):
    result, latency_ms = asyncio.run(
        _infer_competitor_precheck(
            monkeypatch,
            latest_user_text="杂牌车？",
            raw_payload={"cp": 1, "pn": "杂牌车", "cb": "detail"},
        )
    )

    assert latency_ms == 12.0
    assert result == controls.DEFAULT_COMPETITOR_PRECHECK


def test_own_vehicle_name_resets_competitor_precheck(monkeypatch):
    result, _ = asyncio.run(
        _infer_competitor_precheck(
            monkeypatch,
            latest_user_text="瑞虎8是杂牌车吗？",
            raw_payload={"cp": 1, "pn": "瑞虎8", "cb": "detail"},
        )
    )

    assert result == controls.DEFAULT_COMPETITOR_PRECHECK


def test_same_series_variant_with_chinese_digit_resets_competitor_precheck(monkeypatch):
    result, _ = asyncio.run(
        _infer_competitor_precheck(
            monkeypatch,
            latest_user_text="能看下27款瑞虎八P非凡猎鹰500里面吗",
            raw_payload={"cp": 1, "pn": "瑞虎八P非凡猎鹰500", "cb": "detail"},
        )
    )

    assert result == controls.DEFAULT_COMPETITOR_PRECHECK


def test_different_series_with_chinese_digit_keeps_competitor_precheck(monkeypatch):
    result, _ = asyncio.run(
        _infer_competitor_precheck(
            monkeypatch,
            latest_user_text="瑞虎九P怎么样？",
            raw_payload={"cp": 1, "pn": "瑞虎九P", "cb": "detail"},
        )
    )

    assert result["has_competitor_project"] is True
    assert result["competitor_project_name"] == "瑞虎九P"


def test_explicit_external_vehicle_still_keeps_competitor_precheck(monkeypatch):
    result, _ = asyncio.run(
        _infer_competitor_precheck(
            monkeypatch,
            latest_user_text="星越L怎么样？",
            raw_payload={"cp": 1, "pn": "星越L", "cb": "detail"},
        )
    )

    assert result["has_competitor_project"] is True
    assert result["competitor_project_name"] == "星越L"
    assert result["force_competitor_intent"] is True
    assert result["competitor_branch"] == "detail"


def test_inferred_brand_is_never_exposed_as_explicit_external_brand():
    result = controls._parse_competitor_precheck_payload(
        {"cp": 1, "pn": "SU7", "bs": "inferred", "bn": "小米", "cb": "detail"}
    )

    assert result["has_competitor_project"] is True
    assert result["competitor_project_name"] == "SU7"
    assert result["external_brand_source"] == "unknown"
    assert result["external_brand_name"] == ""
    assert result["explicit_external_brand"] is False


def test_directly_mentioned_external_brand_is_preserved_as_explicit():
    result = controls._parse_competitor_precheck_payload(
        {"cp": 1, "pn": "小米SU7", "bs": "explicit", "bn": "小米", "cb": "detail"}
    )

    assert result["external_brand_source"] == "explicit"
    assert result["external_brand_name"] == "小米"
    assert result["explicit_external_brand"] is True


def test_explicit_external_brand_does_not_depend_on_competitor_branch(monkeypatch):
    for latest_user_text, project_name, brand_name, branch in (
        ("大众卖吗？", "大众", "大众", "detail"),
        ("小米汽车怎么样？", "小米汽车", "小米", "comparison"),
        ("理想的配置怎么样？", "理想", "理想", "availability"),
    ):
        result, _ = asyncio.run(
            _infer_competitor_precheck(
                monkeypatch,
                latest_user_text=latest_user_text,
                raw_payload={
                    "cp": 1,
                    "pn": project_name,
                    "et": "brand",
                    "bs": "explicit",
                    "bn": brand_name,
                    "cb": branch,
                },
            )
        )

        assert result["has_competitor_project"] is True
        assert result["competitor_project_name"] == project_name
        assert result["competitor_entity_type"] == "brand"
        assert result["external_brand_source"] == "explicit"
        assert result["external_brand_name"] == brand_name
        assert result["explicit_external_brand"] is True
        assert result["competitor_branch"] == branch


def test_explicit_external_brand_uses_current_scope_brand_in_every_prompt_path():
    for own_brand_names, own_brand_name in (
        (["奇瑞汽车", "奇瑞"], "奇瑞"),
        (["吉利汽车", "吉利"], "吉利"),
    ):
        competitor_precheck = {
            "has_competitor_project": True,
            "competitor_project_name": "小米汽车",
            "external_brand_source": "explicit",
            "external_brand_name": "小米",
            "own_brand_names": own_brand_names,
            "force_competitor_intent": True,
            "competitor_branch": "comparison",
        }

        for prompt_module in (prompts, prompts_no_location, prompts_xfz, prompts_no_location_xfz):
            message = prompt_module.build_competitor_control_message(
                competitor_precheck,
                current_vehicle_context={"current_vehicle_name": "瑞虎8"},
            )

            assert f"这里是{own_brand_name}直播间，您提到的小米品牌我们目前不卖" in message
            assert "competitor_branch 仅用于 external_brand_source=unknown" in message


def test_project_name_copied_as_brand_is_normalized_to_unknown(monkeypatch):
    result, _ = asyncio.run(
        _infer_competitor_precheck(
            monkeypatch,
            latest_user_text="艾瑞泽怎么样？",
            raw_payload={
                "cp": 1,
                "pn": "艾瑞泽",
                "bs": "explicit",
                "bn": "艾瑞泽",
                "cb": "detail",
            },
        )
    )

    assert result["has_competitor_project"] is True
    assert result["competitor_project_name"] == "艾瑞泽"
    assert result["external_brand_source"] == "unknown"
    assert result["external_brand_name"] == ""
    assert result["explicit_external_brand"] is False


def test_unknown_brand_control_message_requires_inventory_to_be_verified():
    message = prompts.build_competitor_control_message(
        {
            "has_competitor_project": True,
            "competitor_project_name": "艾瑞泽",
            "external_brand_source": "unknown",
            "competitor_branch": "availability",
        },
        current_vehicle_context={"current_vehicle_name": "瑞虎8"},
    )

    assert "不得用“我们店”给出任何正向结论" in message
    assert "具体信息需实时核实" in message
    assert "今天现场主推的是瑞虎8" in message


def test_generic_brand_challenge_intent_competitor_is_corrected_to_product():
    result = controls._parse_intent_classification_payload(
        {"intent": "竞品咨询"},
        latest_user_text="杂牌车？",
    )

    assert result["intent"] == "产品咨询"


def test_generic_brand_challenge_resistance_defaults_to_trust_risk():
    result = controls._apply_resistance_polarity_guards(
        mapped_payload={"is_resistance": False, "category": "none", "raw_category": "n"},
        latest_user_text="杂牌车？",
    )

    assert result["is_resistance"] is True
    assert result["category"] == "trust_risk"


def test_model_controls_reconcile_unlisted_brand_challenge_phrase():
    assert controls._is_generic_brand_quality_challenge("这车一看说是杂牌") is False

    result, reason = controls._reconcile_competitor_precheck_with_model_controls(
        {
            "has_competitor_project": True,
            "competitor_project_name": "杂牌",
            "force_competitor_intent": True,
            "competitor_branch": "detail",
        },
        intent_classification={"intent": "产品咨询"},
        resistance_control={"is_resistance": True, "category": "trust_risk", "raw_category": "t"},
        feature_topic={"small": "品牌资历与厂家身份"},
    )

    assert result == controls.DEFAULT_COMPETITOR_PRECHECK
    assert reason == "model_brand_trust_product_signal"


def test_model_controls_keep_explicit_competitor_intent():
    competitor_precheck = {
        "has_competitor_project": True,
        "competitor_project_name": "星越L",
        "force_competitor_intent": True,
        "competitor_branch": "detail",
    }

    result, reason = controls._reconcile_competitor_precheck_with_model_controls(
        competitor_precheck,
        intent_classification={"intent": "竞品咨询"},
        resistance_control={"is_resistance": True, "category": "trust_risk", "raw_category": "t"},
        feature_topic={"small": "品牌资历与厂家身份"},
    )

    assert result == competitor_precheck
    assert reason == ""


def test_model_controls_reconcile_intent_when_competitor_signal_is_off():
    result, reason = controls._reconcile_intent_with_model_controls(
        {"intent": "竞品咨询", "raw_text": "{\"intent\":\"竞品咨询\"}"},
        competitor_precheck=controls.DEFAULT_COMPETITOR_PRECHECK,
        resistance_control={"is_resistance": True, "category": "trust_risk", "raw_category": "t"},
        feature_topic={"big": "品牌背书"},
    )

    assert result["intent"] == "产品咨询"
    assert reason == "model_brand_trust_without_competitor_signal"


def test_same_series_variant_reconciles_competitor_intent_to_product():
    result, reason = controls._reconcile_intent_with_model_controls(
        {"intent": "竞品咨询", "raw_text": "{\"intent\":\"竞品咨询\"}"},
        competitor_precheck=controls.DEFAULT_COMPETITOR_PRECHECK,
        resistance_control={"is_resistance": False, "category": "none", "raw_category": "n"},
        feature_topic={},
        latest_user_text="能看下27款瑞虎八P非凡猎鹰500里面吗",
        live_subject_aliases=["奇瑞瑞虎8"],
        own_vehicle_names=["瑞虎8"],
    )

    assert result["intent"] == "产品咨询"
    assert reason == "known_own_vehicle_reference"


def test_external_vehicle_does_not_reconcile_to_product_when_precheck_hits():
    result, reason = controls._reconcile_intent_with_model_controls(
        {"intent": "竞品咨询"},
        competitor_precheck={
            "has_competitor_project": True,
            "competitor_project_name": "星越L",
            "force_competitor_intent": True,
            "competitor_branch": "detail",
        },
        resistance_control={"is_resistance": False, "category": "none", "raw_category": "n"},
        feature_topic={},
        latest_user_text="星越L和瑞虎8怎么选？",
        live_subject_aliases=["奇瑞瑞虎8"],
        own_vehicle_names=["瑞虎8"],
    )

    assert result["intent"] == "竞品咨询"
    assert reason == ""


def test_intent_classifier_prompt_requires_same_series_variant_to_stay_in_scope():
    prompt = controls.automotive_intent_classification_system_prompt

    assert "瑞虎八P非凡猎鹰500" in prompt
    assert "不得判“竞品咨询”" in prompt


def test_answer_intent_classifier_forwards_scope_context(monkeypatch):
    async def fake_classify(**kwargs):
        assert kwargs["scope_id"] == "scope-123"
        assert kwargs["cache_root"] == ".cache"
        return {"intent": "产品咨询", "latency_ms": 12.0}

    monkeypatch.setattr(controls, "classify_automotive_intent_with_llm", fake_classify)
    result, latency_ms = asyncio.run(
        controls.infer_intent_classification_with_llm(
            client=object(),
            messages=[{"role": "user", "content": "看看瑞虎8"}],
            scope_id="scope-123",
            cache_root=".cache",
        )
    )

    assert result["intent"] == "产品咨询"
    assert latency_ms == 12.0
