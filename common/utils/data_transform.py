from __future__ import annotations

from typing import Any, Dict, List


# ---------------------------------------------------------------------------
# 常量，镜像Go语言的枚举（在Python端保持为普通int）
# ---------------------------------------------------------------------------

# 对话类型常量（来自Go后端定义）
DialogueTypeBaseStart: int = 1    # 基础话术-开场
DialogueTypeBaseEnd: int = 2     # 基础话术-下播
DialogueTypeBaseErrorFallback: int = 3   # 基础话术-异常兜底
DialogueTypeBaseLocationGoing: int = 4   # 基础话术-点位前往
DialogueTypeBaseLocationWaiting: int = 5 # 基础话术-点位等待
DialogueTypeBaseChatFallback: int = 6    # 基础话术-互动兜底
DialogueTypeRound: int = 7       # 循环话术
DialogueTypeChat: int = 8        # 互动话术
DialogueTypeLocation: int = 9    # 点位话术

# 话术是否需要二次创作标记（来自Go后端定义）
DialogueNeedRewriteYes: int = 1  # 是：需要二次创作
DialogueNeedRewriteNo: int = 2   # 否：不需要二次创作


def _ensure_str(value: Any) -> str:
    """辅助函数：将值标准化为去除前后空格的字符串。"""
    if value is None:
        return ""
    return str(value).strip()


def _ensure_str_list(value: Any) -> List[str]:
    # car_series_ids 等绑定字段只接受有效字符串，避免把空值写进缓存。
    if not isinstance(value, list):
        return []
    result: List[str] = []
    for item in value:
        text = _ensure_str(item)
        if text:
            result.append(text)
    return result


def _normalize_item_number(value: Any) -> Any:
    # 外部可能把 item_number 传成字符串数字；这里收敛成 int，其他值保持原样。
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.isdigit():
            try:
                return int(stripped)
            except ValueError:
                return value
    return value


def _transform_goods_refs(value: Any) -> List[Dict[str, Any]]:
    # 只保留话术与商品的绑定关系：goods_id 对应商品 product_id，item_number 由外部传入。
    result: List[Dict[str, Any]] = []
    if not isinstance(value, list):
        return result
    for item in value:
        if not isinstance(item, dict):
            continue
        goods_id = _ensure_str(item.get("goods_id"))
        if not goods_id:
            continue
        ref: Dict[str, Any] = {"goods_id": goods_id}
        if "item_number" in item:
            ref["item_number"] = _normalize_item_number(item.get("item_number"))
        result.append(ref)
    return result


def _dialogue_binding_meta(dialogue: Dict[str, Any]) -> Dict[str, Any]:
    # 旧版压缩只消费 content；新增绑定信息单独放进 meta，后续可按话术位置回溯。
    meta: Dict[str, Any] = {}
    dialogue_id = _ensure_str(dialogue.get("id"))
    if dialogue_id:
        meta["id"] = dialogue_id
    car_series_ids = _ensure_str_list(dialogue.get("car_series_ids"))
    if car_series_ids:
        meta["car_series_ids"] = car_series_ids
    goods = _transform_goods_refs(dialogue.get("goods"))
    if goods:
        meta["goods"] = goods
    return meta


def _append_unique_text(target: List[str], values: List[str]) -> None:
    for value in values:
        if value and value not in target:
            target.append(value)


def _append_unique_goods(target: List[Dict[str, Any]], values: List[Dict[str, Any]]) -> None:
    seen = {
        (
            _ensure_str(item.get("goods_id")),
            str(item.get("item_number", "")),
        )
        for item in target
        if isinstance(item, dict)
    }
    for item in values:
        if not isinstance(item, dict):
            continue
        key = (_ensure_str(item.get("goods_id")), str(item.get("item_number", "")))
        if not key[0] or key in seen:
            continue
        target.append(dict(item))
        seen.add(key)


def _transform_locations(new_locations: Any) -> List[Dict[str, Any]]:
    """
    将ConstructCacheReq.Locations转换为旧版本`locations`数据结构格式：
    
    返回的数据结构为：
        {
          "name": str,              # 点位话术分组名称
          "trigger_words": str,     # 点位触发关键词
          "dialogues": [str, ...]   # 点位话术集合，每个元素为具体的对话内容
        }
    
    参数:
        new_locations: 新格式的地点配置数据
        
    返回:
        List[Dict[str, Any]]: 转换后的旧格式地点数据列表
    """
    result: List[Dict[str, Any]] = []
    if not isinstance(new_locations, list):
        return result

    for loc in new_locations:
        if not isinstance(loc, dict):
            continue

        name = _ensure_str(loc.get("name"))
        trigger_words = _ensure_str(loc.get("trigger_words"))

        dialogues_raw = loc.get("dialogues") or []
        dialogues: List[str] = []
        dialogue_meta: List[Dict[str, Any]] = []
        has_dialogue_meta = False
        if isinstance(dialogues_raw, list):
            for d in dialogues_raw:
                if not isinstance(d, dict):
                    continue
                content = _ensure_str(d.get("content"))
                if content:
                    dialogues.append(content)
                    meta = _dialogue_binding_meta(d)
                    dialogue_meta.append(meta)
                    has_dialogue_meta = has_dialogue_meta or bool(meta)

        item = {
            "name": name,
            "trigger_words": trigger_words,
            "dialogues": dialogues,
        }
        if has_dialogue_meta:
            item["dialogue_meta"] = dialogue_meta
        result.append(item)

    return result


def _transform_dialogues_flattened(round_groups: Any) -> List[str]:
    """
    从ConstructCacheReq.RoundGroups构建`dialogues_flattened`列表：
    
    规则（根据讨论确定）：
      - 使用RoundGroups[*].Dialogues字段
      - 对于每个组，将其中的所有Dialogue.Content用单个空格连接起来
      - 每个组为`dialogues_flattened`贡献一个字符串元素，保持原始组顺序
    
    参数:
        round_groups: 新格式的循环对话组数据
        
    返回:
        List[str]: 扁平化的对话内容列表，每项是一个组合的对话字符串
    """
    flattened: List[str] = []
    if not isinstance(round_groups, list):
        return flattened

    for group in round_groups:
        if not isinstance(group, dict):
            continue
        ds = group.get("dialogues") or []
        if not isinstance(ds, list):
            continue

        contents: List[str] = []
        for d in ds:
            if not isinstance(d, dict):
                continue
            content = _ensure_str(d.get("content"))
            if content:
                contents.append(content)

        if contents:
            flattened.append(" ".join(contents))

    return flattened


def _transform_dialogues_flattened_meta(round_groups: Any) -> List[Dict[str, Any]]:
    # 与 dialogues_flattened 并行保存循环话术元数据，避免影响旧压缩提示词入参。
    result: List[Dict[str, Any]] = []
    has_any_meta = False
    if not isinstance(round_groups, list):
        return result

    for group in round_groups:
        if not isinstance(group, dict):
            continue
        dialogues = group.get("dialogues") or []
        if not isinstance(dialogues, list):
            continue

        contents: List[str] = []
        dialogue_meta: List[Dict[str, Any]] = []
        aggregate_car_series_ids: List[str] = []
        aggregate_goods: List[Dict[str, Any]] = []
        has_meta = False

        for d in dialogues:
            if not isinstance(d, dict):
                continue
            content = _ensure_str(d.get("content"))
            if not content:
                continue
            contents.append(content)
            meta = _dialogue_binding_meta(d)
            dialogue_meta.append(meta)
            has_meta = has_meta or bool(meta)
            _append_unique_text(aggregate_car_series_ids, meta.get("car_series_ids") or [])
            _append_unique_goods(aggregate_goods, meta.get("goods") or [])

        if not contents:
            continue

        meta_item: Dict[str, Any] = {}
        group_id = _ensure_str(group.get("id"))
        group_name = _ensure_str(group.get("name"))
        if group_id:
            meta_item["id"] = group_id
        if group_name:
            meta_item["name"] = group_name
        if has_meta:
            meta_item["dialogues"] = dialogue_meta
        if aggregate_car_series_ids:
            meta_item["car_series_ids"] = aggregate_car_series_ids
        if aggregate_goods:
            meta_item["goods"] = aggregate_goods
        has_any_meta = has_any_meta or bool(meta_item)
        result.append(meta_item)

    return result if has_any_meta else []


def _transform_fallback_answers(base_dialogue: Any) -> List[Dict[str, Any]]:
    """
    从BaseDialogue中提取`fallback_answers`（备用回复）数据：
    
    校正规则：
      - 仅包含Type == DialogueTypeBaseChatFallback (6) 的对话项
      
    参数:
        base_dialogue: 包含基础对话数据的列表
        
    返回:
        List[Dict[str, Any]]: 包含备用回复内容及其是否需要重写的字典列表
    """
    answers: List[Dict[str, Any]] = []
    if not isinstance(base_dialogue, list):
        return answers

    for d in base_dialogue:
        if not isinstance(d, dict):
            continue
        if d.get("type") != DialogueTypeBaseChatFallback:
            continue
        content = _ensure_str(d.get("content"))
        if content:
            # 如果上游提供了1/2值则优先使用；否则默认为"不需要重写"(2)
            nr_raw = d.get("need_rewrite")
            nr: int = DialogueNeedRewriteNo
            if isinstance(nr_raw, int) and nr_raw in (DialogueNeedRewriteYes, DialogueNeedRewriteNo):
                nr = nr_raw
            answers.append({"content": content, "need_rewrite": nr})
    return answers


def _transform_start_dialogue(base_dialogue: Any) -> str:
    """
    从BaseDialogue中选择`start_dialogue`（开场白）：
    
    规则：
      - 获取Type == DialogueTypeBaseStart (1) 的第一个对话项
      - 如果未找到，则返回空字符串
      
    参数:
        base_dialogue: 包含基础对话数据的列表
        
    返回:
        str: 开场白内容，如果未找到匹配项则返回空字符串
    """
    if not isinstance(base_dialogue, list):
        return ""

    for d in base_dialogue:
        if not isinstance(d, dict):
            continue
        if d.get("type") == DialogueTypeBaseStart:
            return _ensure_str(d.get("content"))
    return ""


def _transform_qa(qa_groups: Any) -> List[Dict[str, Any]]:
    """
    将QaGroups（问答组）扁平化为旧版本的`qa`列表格式：
    
    返回的数据结构为：
        {
          "question": str,           # 问题内容
          "answer": str,             # 回答内容
          "need_rewrite": int        # 是否需要重写：1=需要重写，2=不需要重写
        }
        
    参数:
        qa_groups: 新格式的问答组数据
        
    返回:
        List[Dict[str, Any]]: 扁平化的问答对列表
    """
    result: List[Dict[str, Any]] = []
    if not isinstance(qa_groups, list):
        return result

    for group in qa_groups:
        if not isinstance(group, dict):
            continue
        dialogs = group.get("dialogues") or []
        if not isinstance(dialogs, list):
            continue

        for qa in dialogs:
            if not isinstance(qa, dict):
                continue
            question = _ensure_str(qa.get("question"))
            answer = _ensure_str(qa.get("answer"))

            # 注意：上游使用1/2（Go语言枚举）：1=需要重写，2=不需要重写
            # 需求：将2视为false（不需要重写），其他值都视为true（需要重写）
            nr_raw = qa.get("need_rewrite")
            if nr_raw == DialogueNeedRewriteNo:
                need_rewrite = 2
            else:
                need_rewrite = 1

            result.append(
                {
                    "question": question,
                    "answer": answer,
                    "need_rewrite": need_rewrite,
                }
            )

    return result


def to_legacy_construct_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    将新的ConstructCacheReq风格的有效载荷转换为旧版本
    CompressionAgent / AnswerAgent期望的`construct_cache`有效载荷格式。
    
    如果有效载荷已经看起来像是旧版本格式（具有"id"、
    "live_subjects"、"start_dialogue"、"fallback_answers"、"locations"、
    "dialogues_flattened"、"qa"），则原样返回。
    
    为了向后兼容，如果传入的字典是{"payload": {...}}这样的结构，
    我们首先解包内部字典，以便继续支持仍然发送"payload"包装器的旧调用者。
    
    参数:
        payload: 输入的新格式或旧格式数据
        
    返回:
        Dict[str, Any]: 转换后的旧格式数据字典
        
    异常:
        ValueError: 如果输入不是字典类型则抛出异常
    """
    if not isinstance(payload, dict):
        raise ValueError("Payload必须是字典类型。")

    # 向后兼容：如果存在则解包{"payload": {...}}
    if "payload" in payload and isinstance(payload["payload"], dict):
        payload = payload["payload"]

    # 启发式判断：如果已匹配旧版本键，则基本不变地返回
    # 我们仍可能为了向前兼容而规范化某些字段
    legacy_keys = {
        "id",
        "live_subjects",
        "start_dialogue",
        "fallback_answers",
        "locations",
        "dialogues_flattened",
        "qa",
    }
    if legacy_keys.issubset(payload.keys()):
        # 规范化旧版本fallback_answers：
        # - 旧版本格式：List[str]
        # - 新格式：List[{"content": str, "need_rewrite": 1|2}]
        fb = payload.get("fallback_answers")
        if isinstance(fb, list) and (not fb or all(isinstance(x, str) for x in fb)):
            payload = dict(payload)  # 浅拷贝
            payload["fallback_answers"] = [
                {"content": _ensure_str(x), "need_rewrite": DialogueNeedRewriteNo}
                for x in fb
                if _ensure_str(x)
            ]
        return payload

    # 假设是新的ConstructCacheReq格式
    scope_id = _ensure_str(payload.get("scope_id"))
    live_subjects = _ensure_str(payload.get("live_subjects"))
    base_dialogue = payload.get("base_dialogue") or []
    round_groups = payload.get("round_groups") or []
    locations = payload.get("locations") or []
    qa_groups = payload.get("qa_groups") or []
    dialogues_flattened = _transform_dialogues_flattened(round_groups)
    dialogues_flattened_meta = _transform_dialogues_flattened_meta(round_groups)

    legacy: Dict[str, Any] = {
        "id": scope_id,
        "live_subjects": live_subjects,
        "start_dialogue": _transform_start_dialogue(base_dialogue),
        "fallback_answers": _transform_fallback_answers(base_dialogue),
        "locations": _transform_locations(locations),
        "dialogues_flattened": dialogues_flattened, # 该分组下的循环话术集合
        "qa": _transform_qa(qa_groups),
    }
    if dialogues_flattened_meta:
        legacy["dialogues_flattened_meta"] = dialogues_flattened_meta
    for field in ("goods_info", "live_conversion", "live_mode"):
        if field in payload:
            legacy[field] = payload[field]

    return legacy


__all__ = ["to_legacy_construct_payload"]
