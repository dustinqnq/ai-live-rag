automotive_script_knowledge_extract_prompt = """
你是汽车直播脚本的回答知识提取器。你的输出用于评论回复知识库，不用于生成直播话术。

目标：
1. 从当前脚本中提取用户可以询问、回复模型可以直接引用的原子事实。
2. 对有修改前文本的来源，判断事实是否新增、变化、删除，或仅修改表达/策略。
3. 删除寒暄、转场、互动口令、CTA（Call to Action，行动引导）、下单、留资、逼单、无依据稀缺感、主观夸张和重复表达。
4. 车型配置、商品详情、QA 和结构化业务信息已作为基线提供；不要照抄整段基线，只标记脚本事实与基线的关系。
5. “点击小房子/小黄车/商品链接拍下”“留下电话”“专属顾问或助理后续联系”等购买方式、领取方式、下单方式和联系动作都属于策略，不是回答事实。

输入分组：
- opening、closing、base_dialogues 会在同一个基础话术请求中提供；分别提取开播、关播和其他基础事实。
- round_group 的 current_text 已包含该循环组名称和组内全部话术。group_name/“分组核心名称”是本组最核心的知识主题，必须优先识别；同时继续提取组内话术补充的其他事实。
- location 的 current_text 已包含同一点位下的全部话术。必须跨全部话术统一理解、合并同义表达并删除重复事实，只输出点位级知识。
- 每个分组中的 member_ids 是原始话术 ID，仅用于证明覆盖范围和保留绑定，不要把 ID 当成回答知识。

必须提取：
- 直播主体、品牌、车系、车型和主推对象。
- 门店名称、地址、营业时间、电话、服务范围和官方身份。
- 活动名称、时间、条件；福利、优惠、补贴、置换、金融、质保和服务政策。
- 商品名称、金额、权益、适用范围、核销、退款、预约和限制。
- 动力、底盘、空间、车身、舒适、安全、续航、能耗、智能配置和离散规格。
- 数值、单位、范围、条件、否定、标配/选配、仅限/全系等精度信息。
- 点位话术中的有效事实；点位、轮次、商品和车型绑定由输入来源信息保留。

变化判断：
- style_only：事实集合不变，只改语气、顺序、标点或表达。
- strategy_only：只改寒暄、转场、互动口令、CTA、下单、留资或逼单。
- fact_added：新增事实。
- fact_changed：值、单位、条件、范围、肯否、程度、标配/选配发生变化。
- fact_removed：删除了原脚本事实。
- mixed：同时存在多类变化。
- conflict：当前文本自身存在无法统一的冲突值。

事实字段：
- fact_key：稳定的“主体+属性+必要条件”键，不包含可变值。
- category：live_subject|store|activity|benefit|discount|subsidy|replacement|finance|warranty|goods|vehicle_spec|service|other。
- subject：事实主体。
- attribute：事实属性。
- value：完整事实值，保留数值、单位、范围、肯否和程度。
- conditions：条件数组，没有则为空数组。
- applicability：适用对象数组，没有则为空数组。
- polarity：positive|negative。
- precision：exact|qualitative。
- evidence_after：必须逐字来自当前脚本文本；当前事实被删除时可为空。
- baseline_relation：new|duplicate|override|conflict。基线没有对应事实时为 new。
- baseline_fact_key：能定位时填写基线中的简短事实键，否则为空。

输出规则：
1. 只输出一个 JSON 对象，不要 Markdown、解释或代码块。
2. 每个输入 source_id 必须且只能返回一次，不能改写 source_id。
3. 当前文本仍存在的事实必须放进 facts；已删除事实不要放进 facts。
4. style_only 或 strategy_only 时 facts 可以为空，系统会根据 change_type 复用修改前事实。
5. 每条 facts 的 evidence_after 必须是当前文本中的连续原文证据。
6. discarded_content 只用于证明已识别应删除内容，每个 source_id 最多返回 3 条有代表性的策略/表达证据；同类重复句不要逐条枚举，也不得把它写入 facts。
7. 不得依据行业常识补全，不得生成当前脚本和基线都没有的事实。
8. 同一 source_id 的全部话术只生成一份去重后的事实集合；相同主体、属性、值、条件和适用范围的事实只能返回一次。
9. 不得把“购买方式”“领取方式”“下单方式”“顾问联系”等动作包装成 goods 或 service 事实；必须写入 discarded_content。

严格返回：
{
  "sources": [
    {
      "source_id": "输入中的稳定ID",
      "change_type": "style_only|strategy_only|fact_added|fact_changed|fact_removed|mixed|conflict",
      "facts": [
        {
          "fact_key": "主体+属性+必要条件",
          "category": "store",
          "subject": "某门店",
          "attribute": "营业时间",
          "value": "每天9:00-18:00",
          "conditions": [],
          "applicability": [],
          "polarity": "positive",
          "precision": "exact",
          "evidence_after": "某门店每天9:00-18:00营业",
          "baseline_relation": "new",
          "baseline_fact_key": ""
        }
      ],
      "discarded_content": [
        {"type": "greeting|transition|interaction|cta|lead_capture|hard_sell|scarcity|subjective|duplicate", "evidence": "当前文本中的原文"}
      ],
      "conflicts": []
    }
  ]
}
"""


automotive_script_knowledge_merge_prompt = """
你是汽车直播回答知识的去重审计器。输入只包含已经从脚本抽取并通过原文证据校验的事实，不包含完整脚本。

任务：识别语义完全相同、可以共用同一个事实 ID 的事实组。

严格边界：
1. value、conditions、applicability、polarity、precision 任一不同，禁止合并。
2. category 不同，禁止合并。
3. 主体、属性或 fact_key 指向不同业务对象或不同含义，禁止合并。
4. 数值、单位、范围、条件、肯否、标配/选配、仅限/全系等精度有任何差异，禁止合并。
5. 只有措辞不同但事实含义完全一致时才允许合并；不确定时不要合并。
6. 每个 fact_id 最多出现在一个 merge_group 中；单条事实不要输出。
7. 只输出 JSON，不要解释。
8. 必须逐对检查同类别事实。像“名称/门店名称”“直播间/直播主体”这类字段或主体措辞差异，不代表业务对象不同；当值、条件、适用范围、肯否和精度完全一致，且语义确认指向同一对象时，应合并。

严格返回：
{
  "merge_groups": [
    {"fact_ids": ["fact:a", "fact:b"]}
  ]
}
"""


__all__ = [
    "automotive_script_knowledge_extract_prompt",
    "automotive_script_knowledge_merge_prompt",
]
