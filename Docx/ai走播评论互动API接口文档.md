# AI Live RAG API 接口文档

## 基础信息

- **服务名称**: AI Live RAG – Compression Service
- **基础路径**: `http://localhost:8001`
- **数据格式**: JSON
- **字符编码**: UTF-8

---

## 通用响应格式

所有接口统一返回以下格式：

```json
{
  "code": 0,
  "msg": "",
  "err_details": "",
  "data": {}
}
```

| 字段 | 类型 | 说明 |
|------|------|------|
| code | int | 状态码，0 表示成功，非 0 表示错误 |
| msg | string | 错误信息（成功时为空字符串） |
| err_details | string | 详细错误信息，用于排查问题 |
| data | object | 各接口自定义的响应数据 |

---

## 1. 构建缓存接口

### 接口信息

- **接口路径**: `/construct_cache`
- **请求方式**: `POST`
- **Content-Type**: `application/json`

### 接口描述

构建直播话术缓存，包括基础话术、循环话术、点位话术、QA 问答的压缩处理，以及核心卖点、留资钩子、留资渠道词等营销资产缓存。由于不同行业的核心卖点特征和缓存提取逻辑不同，调用方必须显式传入 `industry`，服务端会基于该字段选择对应行业的缓存构建分支。由于压缩操作较慢（平均超过 5 秒），该接口采用异步处理模式，立即返回一个 `job_id`，客户端需要通过 `/get_cache_state` 接口轮询获取任务状态。

### 请求参数

#### 1.1 请求体结构

```json
{
  "scope_id": "684D0C4A-8B0E-454B-AE0D-237D36F1288E",
  "live_subjects": "运营主体：四季花园、测试",
  "industry": "real_estate",
  "base_dialogue": [
    {
      "id": "a0c573c4-a58d-42fc-b4fa-565743809c4a",
      "type": 1,
      "content": "这是开场话术",
      "need_rewrite": 1
    }
  ],
  "round_groups": [
    {
      "id": "1e18030e-3dc7-4887-9540-9d70ded23309",
      "name": "循环1",
      "dialogues": [
        {
          "id": "c2df54c5-8d9e-433d-9397-02a251619bf8",
          "type": 7,
          "content": "循环话术1",
          "need_rewrite": 1
        }
      ]
    }
  ],
  "locations": [
    {
      "id": "da372193-2c02-4639-97f1-67f5cc2646c0",
      "name": "点位1",
      "trigger_words": "触发词1,触发词2",
      "dialogues": [
        {
          "id": "f57ba116-522c-4944-9963-0cbf81d738d8",
          "type": 9,
          "content": "点位话术1.1",
          "need_rewrite": 1
        }
      ]
    }
  ],
  "qa_groups": [
    {
      "id": "4dfb6562-8dfd-4b89-ad77-80c48186dd91",
      "name": "QA分组1",
      "dialogues": [
        {
          "id": "7a37dda9-425d-413d-b2a5-41f78f9111be",
          "question": "QA问题1",
          "answer": "QA答案1",
          "need_rewrite": 1
        }
      ]
    }
  ],
  "car_series_specs": [
    {
      "series_name": "宝马i5(进口)",
      "car_specs": [
        {
          "spec_name": "宝马i5(进口) 2026款 M60 xDrive",
          "spec_detail": {
            "factory": "宝马(进口)",
            "energy_type": "纯电动"
          }
        }
      ]
    }
  ]
}
```

#### 1.2 参数详细说明

##### 1.2.1 枚举值说明

**话术类型（type 字段）**：

| 值 | 类型名称 | 说明 | 适用场景 |
|----|---------|------|---------|
| 1 | 基础话术-开场 | 直播开始时的开场白 | base_dialogue |
| 2 | 基础话术-下播 | 直播结束时的结束语 | base_dialogue |
| 3 | 基础话术-异常兜底 | 出现异常时的兜底话术 | base_dialogue |
| 4 | 基础话术-点位前往 | 前往某个点位时的过渡话术 | base_dialogue |
| 5 | 基础话术-点位等待 | 在点位等待时的话术 | base_dialogue |
| 6 | 基础话术-互动兜底 | 互动时的兜底话术 | base_dialogue |
| 7 | 循环话术 | 循环播放的常规话术 | round_groups.dialogues |
| 8 | 互动话术 | 用户互动时的话术 | 目前未使用 |
| 9 | 点位话术 | 特定点位的话术 | locations.dialogues |

**是否需要二创（need_rewrite 字段）**：

| 值 | 说明 | 含义 |
|----|------|------|
| 1 | 是 | 需要二创，系统会对话术进行压缩和改写 |
| 2 | 否 | 不需要二创，保持原始内容不变 |

##### 1.2.2 完整参数说明表

| 参数路径 | 参数名 | 类型 | 必填 | 说明 | 示例值 |
|---------|--------|------|------|------|--------|
| - | scope_id | string | 是 | 作用域ID，一般传入脚本ID，用于标识唯一的缓存数据 | "684D0C4A-8B0E-454B-AE0D-237D36F1288E" |
| - | live_subjects | string | 是 | 运营主体描述 | "运营主体：四季花园、测试" |
| - | industry | string | 是 | 行业标识，用于明确标识脚本所属的行业类别，并决定本次请求进入哪个行业的缓存构建分支。当前已注册：`real_estate`、`automotive`。**注意：生产环境会验证传入的行业参数与租户所属行业是否一致** | "real_estate" |
| - | base_dialogue | array | 是 | 基础话术集合，包含开场、下播、异常兜底、点位前往、点位等待、互动兜底等 | - |
| base_dialogue[] | id | string | 是 | 话术唯一标识符（UUID格式） | "a0c573c4-a58d-42fc-b4fa-565743809c4a" |
| base_dialogue[] | type | int | 是 | 话术类型，取值范围 1-6，见上方"话术类型"说明 | 1 |
| base_dialogue[] | content | string | 是 | 话术内容 | "欢迎来到我的直播间，今天给大家带来超值优惠！" |
| base_dialogue[] | need_rewrite | int | 是 | 是否需要二创，1=是，2=否 | 1 |
| - | round_groups | array | 是 | 循环话术分组集合 | - |
| round_groups[] | id | string | 是 | 分组唯一标识符（UUID格式） | "1e18030e-3dc7-4887-9540-9d70ded23309" |
| round_groups[] | name | string | 是 | 分组名称，用于标识不同的循环话术组 | "循环1" |
| round_groups[] | dialogues | array | 是 | 该分组下的循环话术集合 | - |
| round_groups[].dialogues[] | id | string | 是 | 话术唯一标识符（UUID格式） | "c2df54c5-8d9e-433d-9397-02a251619bf8" |
| round_groups[].dialogues[] | type | int | 是 | 话术类型，固定为 7（循环话术） | 7 |
| round_groups[].dialogues[] | content | string | 是 | 话术内容 | "这款产品真的是性价比之王" |
| round_groups[].dialogues[] | need_rewrite | int | 是 | 是否需要二创，1=是，2=否 | 1 |
| - | locations | array | 是 | 点位话术分组集合 | - |
| locations[] | id | string | 是 | 点位唯一标识符（UUID格式） | "da372193-2c02-4639-97f1-67f5cc2646c0" |
| locations[] | name | string | 是 | 点位名称，用于标识不同的展示位置 | "点位1" |
| locations[] | trigger_words | string | 是 | 点位触发关键词，多个关键词用逗号分隔 | "触发词1,触发词2" |
| locations[] | dialogues | array | 是 | 该点位的话术集合 | - |
| locations[].dialogues[] | id | string | 是 | 话术唯一标识符（UUID格式） | "f57ba116-522c-4944-9963-0cbf81d738d8" |
| locations[].dialogues[] | type | int | 是 | 话术类型，固定为 9（点位话术） | 9 |
| locations[].dialogues[] | content | string | 是 | 话术内容 | "这是点位话术1.1" |
| locations[].dialogues[] | need_rewrite | int | 是 | 是否需要二创，1=是，2=否 | 1 |
| - | qa_groups | array | 是 | QA问答分组集合 | - |
| qa_groups[] | id | string | 是 | 分组唯一标识符（UUID格式） | "4dfb6562-8dfd-4b89-ad77-80c48186dd91" |
| qa_groups[] | name | string | 是 | 分组名称，用于标识不同的QA分组 | "QA分组1" |
| qa_groups[] | dialogues | array | 是 | 该分组下的QA问答集合 | - |
| qa_groups[].dialogues[] | id | string | 是 | 问答唯一标识符（UUID格式） | "7a37dda9-425d-413d-b2a5-41f78f9111be" |
| qa_groups[].dialogues[] | question | string | 是 | 问题内容 | "这个产品多少钱？" |
| qa_groups[].dialogues[] | answer | string | 是 | 答案内容 | "这款产品原价199元，今天直播间特价99元" |
| qa_groups[].dialogues[] | need_rewrite | int | 是 | 是否需要二创，1=是，2=否 | 1 |
| - | car_series_specs | array<object> | 否 | 汽车行业专用：车系下不同车型的详细配置参数。仅做存储，不参与当前压缩与卖点提取逻辑 | - |
| car_series_specs[] | series_name | string | 否 | 车系名称 | "宝马i5(进口)" |
| car_series_specs[] | car_specs | array<object> | 否 | 该车系下的车型配置列表 | - |
| car_series_specs[].car_specs[] | spec_name | string | 否 | 车型名称 | "宝马i5(进口) 2026款 M60 xDrive" |
| car_series_specs[].car_specs[].spec_detail | object | 否 | 单车型详细配置对象，结构保持上游原样透传 | - |

##### 1.2.3 入参格式兼容说明

**payload 嵌套支持**：

请求体支持 `{payload: {...}}` 包装格式，内部字典与顶层字段等价。系统会自动解包 `payload`。

```json
{
  "industry": "general",
  "payload": {
    "scope_id": "project_001",
    "live_subjects": "新款SUV直播",
    "base_dialogue": [...],
    "round_groups": [...],
    "locations": [...],
    "qa_groups": [...]
  }
}
```

**旧格式兼容**：

如果请求体中包含以下旧格式字段（如 `id`、`start_dialogue`、`fallback_answers`、`dialogues_flattened`、`qa`），将直接作为 `original_params.json` 保存，不进行格式转换。

**已废弃字段**：

以下字段传入后会被自动丢弃，不会进入缓存：

| 字段 | 说明 |
|------|------|
| `industry_knowledge` | 已废弃，使用行业侧的压缩 Prompt 替代 |
| `industry_knowledge_db` | `industry_knowledge` 的别名，同样废弃 |

##### 1.2.4 `industry` 字段使用规则

1. `industry` 为必填字段，调用方必须显式传递，不能依赖租户归属做默认推断。
2. 服务端会基于 `industry` 选择对应行业的缓存构建逻辑，不同行业会走不同的核心卖点提取与压缩分支。
3. 构建完成后，系统会在缓存目录中写入 `industry.json`，用于记录当前 `scope_id` 对应缓存所属行业。
4. 构建完成后，系统会在缓存目录中写入 `original_params.json`，用于保存本次 `construct_cache` 的原始入参，便于后续重建缓存。

##### 1.2.5 缓存元数据文件说明

构建完成后，`{cache_root}/{scope_id}/` 目录下会额外维护以下元数据文件：

| 文件名 | 说明 |
|------|------|
| `industry.json` | 保存当前缓存的行业元数据，例如 `{"id": "scope_id", "industry": "automotive"}` |
| `original_params.json` | 保存业务侧传入的完整原始构建参数，供后续 `update_cache` 或排查问题时复用 |
| `car_series_specs.json` | 仅汽车行业且请求里传入 `car_series_specs` 时写入，保存车系下不同车型的详细配置参数原文 |

##### 1.2.6 行业卖点缓存结构说明

`sell_point.json` 会按行业采用不同的 `result` 结构：

1. 地产行业：`result[一级价值分类][细分价值点] = 卖点数组`。
2. 汽车行业：`result[车型][一级价值分类][细分价值点] = 卖点数组`。

汽车行业固定使用八类价值枚举：`空间与家用`、`动力与续航`、`智能与科技`、`购车成本`、`安全与防护`、`用车成本`、`外观与内饰`、`售后与服务`。构建侧会兼容历史汽车维度直出结构，并在重写时归一到 `通用/全系车型` 或明确车型名下。

##### 1.2.7 留资渠道缓存结构说明

`lead_capture_channel.json` 是构建缓存阶段生成的内部业务缓存文件，不需要调用方额外传参。

该文件只表示“回复里可使用的留资渠道/动作入口”，不表示用户是否已留资，也不表示本轮一定要触发留资。

示例：

```json
{
  "version": 1,
  "ok": true,
  "enabled": true,
  "channels": [
    {
      "id": "click_link",
      "label": "小黄车",
      "channel_type": "onscreen_link",
      "evidence": "下方小黄车已经上架",
      "source_key": "full_payload"
    },
    {
      "id": "private_message",
      "label": "私信",
      "channel_type": "direct_message",
      "evidence": "想了解可以私信主播",
      "source_key": "full_payload"
    }
  ],
  "meta": {
    "extractor": "rule_only_v1"
  }
}
```

说明：

1. `id` 是内部 canonical id，`label` 是回复可见渠道词。
2. `小黄车` 和 `点击下方链接` 都可归一到 `click_link`，但回复时以实际抽取到的 `label` 为准。
3. 当 `channels=[]` 时，`/answer` 内部会默认使用 `关注主播` 作为留资动作词。
4. `full_prompt` 与 `no_location_prompt` 都使用同一个后端 `lead_capture_policy`，不会各自决定默认渠道。

### 响应参数

#### 成功响应

```json
{
  "code": 0,
  "msg": "",
  "err_details": "",
  "data": {
    "accepted": true,
    "job_started": true,
    "job_id": "550e8400-e29b-41d4-a716-446655440000",
    "cache_metadata": {
      "scope_id": "684D0C4A-8B0E-454B-AE0D-237D36F1288E",
      "changed": true,
      "operation": "created",
      "original_params": "created",
      "industry": "created",
      "success": true,
      "files": {
        "original_params.json": {
          "file": "original_params.json",
          "path": "/nas/.cache/684D0C4A-8B0E-454B-AE0D-237D36F1288E/original_params.json",
          "action": "created",
          "success": true,
          "error": null
        },
        "industry.json": {
          "file": "industry.json",
          "path": "/nas/.cache/684D0C4A-8B0E-454B-AE0D-237D36F1288E/industry.json",
          "action": "created",
          "success": true,
          "error": null
        }
      },
      "errors": []
    },
    "job_error": null
  }
}
```

| 字段名 | 类型 | 说明 |
|--------|------|------|
| code | int | 只表示 `original_params.json` 与 `industry.json` 两个元数据文件是否处理成功。`0` 表示两个文件均已创建/替换/确认不变成功；非 0 表示两个文件至少有一个未处理成功，或缺少写入这两个文件所需的关键入参 |
| msg | string | 当 `code=0` 时通常为空；如果元数据已成功但后台任务启动失败，则可能为 `Failed to start job`，此时仍应以 `job_started=false` 判断任务未启动 |
| err_details | string | 元数据同步失败或后台任务启动失败时的详情。注意：后台业务缓存构建失败不在本接口的 `code` 中表达，需要通过 `/get_cache_state` 查询 |
| accepted | boolean | 后台任务是否已成功启动。`true` 表示可以使用 `job_id` 轮询；`false` 表示元数据可能已成功，但没有可轮询的后台任务 |
| job_started | boolean | 同 `accepted`，用于直观表达后台任务是否启动成功 |
| job_id | string/null | 任务ID。仅当 `job_started=true` 时有值，用于后续通过 `/get_cache_state` 查询异步构建状态。每次调用都会生成新的 UUID，不等同于 `scope_id` |
| cache_metadata | object | 缓存元数据同步结果。接口返回前会先同步 `{cache_root}/{scope_id}/original_params.json` 与 `{cache_root}/{scope_id}/industry.json`，再启动后台构建任务 |
| cache_metadata.scope_id | string | 本次写入元数据的 scope ID，来自请求入参 `scope_id` |
| cache_metadata.changed | boolean | 元数据文件是否发生写入变化。`true` 表示至少有一个元数据文件被创建或替换；`false` 表示本次无需改写 |
| cache_metadata.operation | string | 本次元数据同步的汇总动作，候选值见下表 |
| cache_metadata.original_params | string | `original_params.json` 的单文件动作摘要，候选值见下表。兼容旧下游保留 |
| cache_metadata.industry | string | `industry.json` 的单文件动作摘要，候选值见下表。兼容旧下游保留 |
| cache_metadata.success | boolean | 两个元数据文件的处理是否全部成功。`true` 表示 `files` 中每个文件的 `success` 都为 `true`；`false` 表示至少一个文件创建/替换/校验失败 |
| cache_metadata.files | object | 按文件名展开的处理结果，当前包含 `original_params.json` 与 `industry.json` |
| cache_metadata.files.*.file | string | 文件名 |
| cache_metadata.files.*.path | string | 实际处理路径 |
| cache_metadata.files.*.action | string | 该文件本次动作，候选值同 `original_params` / `industry` |
| cache_metadata.files.*.success | boolean | 该文件本次动作是否处理成功。`created/replaced/unchanged` 只有在 `success=true` 时才表示创建成功、替换成功或确认无需改写 |
| cache_metadata.files.*.error | string/null | 该文件失败时的错误信息；成功时为 `null` |
| cache_metadata.errors | array | 失败文件列表。全部成功时为空数组 |
| job_error | object/null | 后台任务启动失败时的错误对象。该字段不影响 `code`，因为 `code` 只绑定元数据文件落盘结果 |

#### cache_metadata 候选值说明

**cache_metadata.operation**：

| 候选值 | 说明 |
|--------|------|
| created | 至少有一个元数据文件原先不存在，本次已创建；且没有文件发生替换 |
| replaced | 至少有一个元数据文件原先存在但内容不同，本次已替换。优先级高于 `created` |
| unchanged | 两个元数据文件均已存在且内容与本次请求一致，本次未改写 |
| updated | 内部通用同步函数的混合状态，例如部分文件跳过、部分文件不变。当前 `/construct_cache` 正常链路会补齐 `industry`，通常不会返回该值 |
| skipped | 内部通用同步函数在缺少可用行业信息时可能出现。当前 `/construct_cache` 正常链路会补齐 `industry`，通常不会返回该值 |

**cache_metadata.original_params / cache_metadata.industry**：

| 候选值 | 说明 |
|--------|------|
| created | 目标文件原先不存在，本次已创建 |
| replaced | 目标文件原先存在，但内容与本次应写入内容不同，本次已替换 |
| unchanged | 目标文件原先存在，且内容与本次应写入内容一致，本次未改写 |
| skipped | 仅 `industry` 理论上可能出现，表示无法确定行业信息而跳过写入。当前 `/construct_cache` 正常链路会补齐 `industry`，通常不会返回 |

#### 元数据同步与后台构建关系

1. `/construct_cache` 接口在返回前会先写入或校验 `original_params.json` 与 `industry.json`，因此 `cache_metadata.files` 反映的是接口返回前每个元数据文件已经完成或失败的处理结果。
2. `job_id` 只用于 Redis 中的异步任务状态查询，Redis key 为 `construct_job:{job_id}`。它不参与业务缓存目录命名。
3. 业务缓存目录仍以 `scope_id` 命名，即 `{cache_root}/{scope_id}/`。
4. 后台构建任务会继续执行压缩缓存生成或增量更新。如果业务缓存文件已完整且入参无业务变化，压缩链路可能跳过重建，但元数据文件仍会保持最新。
5. 如果元数据同步失败，接口返回非 0 `code`、`msg=Failed to sync cache metadata`，`data.cache_metadata.success=false`，且不会启动后台构建任务。
6. 如果元数据同步成功但后台任务启动失败，接口仍返回 `code=0`，同时 `data.job_started=false`、`data.job_id=null`、`data.job_error` 包含启动失败原因。
7. 如果后台业务缓存构建失败，`/construct_cache` 的同步返回仍可能是 `code=0`，调用方需要通过 `/get_cache_state?job_id=...` 查询到 `status=error` 与错误详情。`raw.json`、`compressed.json`、`strict_qa.json`、`trace.json`、`sell_point.json`、`lead_capture_channel.json` 等业务缓存失败不再通过本接口 `code` 表达。

#### 边界场景说明

| 场景 | code | job_started | job_id | 主要查看字段 | 说明 |
|------|------|-------------|--------|--------------|------|
| `{cache_root}/{scope_id}` 目录创建失败 | 非 0 | false | null | `cache_metadata.files.*.success/error` | 目录创建是 `original_params.json` / `industry.json` 落盘的一部分；目录不可创建等同于元数据落盘失败 |
| `original_params.json` 或 `industry.json` 写入/替换失败 | 非 0 | false | null | `cache_metadata.files["文件名"].success/error` | 任一元数据文件失败，接口不会启动后台构建任务 |
| 元数据落盘成功，但 Redis 写任务状态或后台任务启动失败 | 0 | false | null | `job_error`、`msg`、`err_details` | `code=0` 仍成立，因为两个元数据文件已处理成功；但没有可轮询的 `job_id` |
| 元数据落盘成功，后台任务启动成功 | 0 | true | UUID | `job_id`，然后轮询 `/get_cache_state` | 可以使用 `job_id` 查询 `construct_job:{job_id}` 的 Redis 状态 |
| 后台业务缓存构建失败 | 0 | true | UUID | `/get_cache_state.status/error` | `raw.json`、`compressed.json`、`strict_qa.json`、`trace.json`、`sell_point.json` 失败不改变本接口 `code` |
| 进入接口后的业务入参校验失败，例如 `scope_id` 为空或 `industry` 不支持 | 非 0 | false | null | `request_error`、`msg`、`err_details` | 因缺少落盘所需关键条件，无法完成两个元数据文件处理 |
| FastAPI/Pydantic 在进入接口前拦截，例如 JSON 非法或请求体类型无法解析 | HTTP 422 | - | - | FastAPI 默认 422 响应体 | 这类错误不会进入 `construct_cache` 函数，通常不返回统一 `ApiResponse.code` |

#### 失败响应

```json
{
  "code": 500,
  "msg": "Failed to initialize job in Redis",
  "err_details": "Connection refused",
  "data": null
}
```

### 错误码说明

| 错误码 | 说明 |
|--------|------|
| 0 | 成功 |
| 非 0（当前为 500） | 请求进入 `/construct_cache` 后，因 `industry` 不支持、`scope_id` 缺失/为空、元数据写入失败等原因，无法完成 `original_params.json` / `industry.json` 处理 |
| 0 且 `job_started=false` | `original_params.json` / `industry.json` 已处理成功，但 Redis 连接失败或后台任务启动失败；此时没有可轮询的 `job_id` |

### 请求示例

```bash
curl -X POST "http://localhost:8001/construct_cache" \
  -H "Content-Type: application/json" \
  -d '{
    "scope_id": "684D0C4A-8B0E-454B-AE0D-237D36F1288E",
    "live_subjects": "运营主体：四季花园、测试",
    "base_dialogue": [
      {
        "id": "a0c573c4-a58d-42fc-b4fa-565743809c4a",
        "type": 1,
        "content": "这是开场话术",
        "need_rewrite": 1
      },
      {
        "id": "d050656b-43c2-446b-afae-14f7b8fc7aa5",
        "type": 2,
        "content": "这是下播话术",
        "need_rewrite": 1
      },
      {
        "id": "fb7c0e53-952d-478b-8027-6e8ce4f795ec",
        "type": 3,
        "content": "这是异常兜底话术",
        "need_rewrite": 2
      },
      {
        "id": "983031b3-bc78-4483-8811-3ff3327e434f",
        "type": 4,
        "content": "这是点位前往话术",
        "need_rewrite": 1
      },
      {
        "id": "a7edd8d9-92ea-4713-88ff-695bd0b56601",
        "type": 5,
        "content": "这是点位等待话术",
        "need_rewrite": 1
      },
      {
        "id": "e039d246-8803-4dcf-9376-be4912b63db3",
        "type": 6,
        "content": "这是互动兜底话术1",
        "need_rewrite": 1
      },
      {
        "id": "0e2b4c19-0eb9-41c1-a747-d00da2b7c744",
        "type": 6,
        "content": "这是互动兜底话术2",
        "need_rewrite": 1
      }
    ],
    "round_groups": [
      {
        "id": "1e18030e-3dc7-4887-9540-9d70ded23309",
        "name": "循环1",
        "dialogues": [
          {
            "id": "c2df54c5-8d9e-433d-9397-02a251619bf8",
            "type": 7,
            "content": "循环话术1",
            "need_rewrite": 1
          },
          {
            "id": "2340f785-9efc-4b9c-bed0-c05d7ce2c895",
            "type": 7,
            "content": "循环话术2",
            "need_rewrite": 1
          }
        ]
      },
      {
        "id": "f1ac50fa-c7ce-4af5-8ce2-345ce87f6686",
        "name": "循环2",
        "dialogues": [
          {
            "id": "77be124d-4614-44e8-bf5e-2d2fe8c3c488",
            "type": 7,
            "content": "循环话术3",
            "need_rewrite": 1
          },
          {
            "id": "aacecd39-92b4-4be8-959c-67a41850b692",
            "type": 7,
            "content": "循环话术4",
            "need_rewrite": 1
          }
        ]
      }
    ],
    "locations": [
      {
        "id": "da372193-2c02-4639-97f1-67f5cc2646c0",
        "name": "点位1",
        "trigger_words": "触发词1,触发词2",
        "dialogues": [
          {
            "id": "f57ba116-522c-4944-9963-0cbf81d738d8",
            "type": 9,
            "content": "点位话术1.1",
            "need_rewrite": 1
          },
          {
            "id": "66a0632f-070e-410b-8b2a-352d70658f2f",
            "type": 9,
            "content": "点位话术1.2",
            "need_rewrite": 1
          }
        ]
      },
      {
        "id": "bab34146-9d30-41e8-9a64-2d3127ea56df",
        "name": "点位2",
        "trigger_words": "触发词21,触发词22",
        "dialogues": [
          {
            "id": "2a07acbf-686b-41bf-a442-3e9f28c9c497",
            "type": 9,
            "content": "点位话术2.1",
            "need_rewrite": 1
          },
          {
            "id": "cd7d3378-5823-4ee3-911c-e932b56c6728",
            "type": 9,
            "content": "点位话术2.2",
            "need_rewrite": 1
          }
        ]
      }
    ],
    "qa_groups": [
      {
        "id": "4dfb6562-8dfd-4b89-ad77-80c48186dd91",
        "name": "QA分组1",
        "dialogues": [
          {
            "id": "7a37dda9-425d-413d-b2a5-41f78f9111be",
            "question": "QA问题1",
            "answer": "QA答案1",
            "need_rewrite": 1
          },
          {
            "id": "81a65d37-8fd7-4446-b810-7d270b24dd23",
            "question": "QA问题2",
            "answer": "QA答案2",
            "need_rewrite": 1
          }
        ]
      },
      {
        "id": "c9989ceb-4921-4e47-a7b9-4fa3afad4af1",
        "name": "QA分组2",
        "dialogues": [
          {
            "id": "4e4f525e-3477-42ce-8854-568931ab9a86",
            "question": "QA问题3",
            "answer": "QA答案3",
            "need_rewrite": 1
          },
          {
            "id": "e7f9f7d7-119d-4789-949d-30c71c25d0a2",
            "question": "QA问题4",
            "answer": "QA答案4",
            "need_rewrite": 1
          }
        ]
      }
    ]
  }'
```

---

## 2. 获取缓存状态接口

### 接口信息

- **接口路径**: `/get_cache_state`
- **请求方式**: `GET`
- **Content-Type**: `application/json`

### 接口描述

查询 `construct_cache` 任务的状态。由于构建缓存是异步操作，客户端需要通过此接口轮询任务状态。

### 请求参数

#### Query 参数

| 参数名 | 类型 | 必填 | 说明 |
|--------|------|------|------|
| job_id | string | 是 | 任务ID，由 `/construct_cache` 接口返回 |

### 响应参数

#### 成功响应

```json
{
  "code": 0,
  "msg": "",
  "err_details": "",
  "data": {
    "job_id": "550e8400-e29b-41d4-a716-446655440000",
    "status": "finished",
    "error": null
  }
}
```

| 字段名 | 类型 | 说明 |
|--------|------|------|
| job_id | string | 任务ID |
| status | string | 任务状态，见下方"任务状态"说明 |
| error | string | 错误信息，无错误时为 null |

#### 任务状态（status 字段）

| 状态值 | 说明 |
|--------|------|
| pending | 任务已创建，等待执行 |
| running | 任务正在执行中 |
| finished | 任务执行成功 |
| error | 任务执行失败 |

#### 失败响应

**参数缺失**：

```json
{
  "code": 400,
  "msg": "Missing required query parameter 'job_id'",
  "err_details": "You must provide job_id as a query parameter, e.g. /get_cache_state?job_id=<uuid>",
  "data": null
}
```

**任务不存在**：

```json
{
  "code": 404,
  "msg": "Job not found",
  "err_details": "job_id=550e8400-e29b-41d4-a716-446655440000 not found in cache",
  "data": null
}
```

**服务器错误**：

```json
{
  "code": 500,
  "msg": "Failed to read job status from Redis",
  "err_details": "Connection refused",
  "data": null
}
```

### 错误码说明

| 错误码 | 说明 |
|--------|------|
| 0 | 成功 |
| 400 | 请求参数错误，缺少必填参数 |
| 404 | 任务不存在 |
| 500 | 服务器内部错误，如Redis连接失败 |

### 请求示例

```bash
curl -X GET "http://localhost:8001/get_cache_state?job_id=550e8400-e29b-41d4-a716-446655440000"
```

### 轮询建议

建议客户端采用以下轮询策略：

1. 调用 `/construct_cache` 获取 `job_id`
2. 每隔 2-3 秒调用一次 `/get_cache_state`
3. 当 `status` 为 `finished` 或 `error` 时停止轮询
4. 如果轮询超过 60 秒仍未完成，建议超时处理

---

## 3. 行业列表接口

### 接口信息

- **接口路径**: `/industries`
- **请求方式**: `GET`
- **Content-Type**: `application/json`

### 接口描述

列出所有支持的行业及其标识符。

### 请求参数

无

### 响应参数

#### 成功响应

```json
{
  "code": 0,
  "msg": "",
  "err_details": "",
  "data": {
    "industries": ["real_estate", "automotive"]
  }
}
```

| 字段名 | 类型 | 说明 |
|--------|------|------|
| industries | array | 支持的行业标识符列表 |

### 请求示例

```bash
curl -X GET "http://localhost:8001/industries"
```

### 支持的行业

| 行业标识 | 中文名称 | 状态 |
|----------|----------|------|
| real_estate | 房地产 | ✅ 已实现 |
| automotive | 汽车 | ✅ 已实现 |

---

## 4. 回答问题接口

### 接口信息

- **接口路径**: `/answer`
- **请求方式**: `POST`
- **Content-Type**: `application/json`

### 接口描述

根据用户问题和可选的多轮上下文，从已构建的缓存中检索并生成回答。接口支持单轮 `question`、多轮 `messages`，并会结合缓存内容、严格 QA、点位识别、留资渠道策略和行业策略返回最终结果。请求体包含 `live_context` 字段，用于传递当前直播间的实时内容。

### 请求参数

#### 请求体结构

```json
{
  "question": "周边配套怎么样？",
  "user_nick_name": "张先生",
  "scope_id": "684D0C4A-8B0E-454B-AE0D-237D36F1288E",
  "live_context": {
    "loop_dialogue": {
      "id": "",
      "timestamp": ""
    },
    "location_dialogue": {
      "id": "",
      "timestamp": ""
    },
    "interaction_guides": [
      "想要看阳台的扣1",
      "想要看客厅的扣2"
    ]
  },
  "model": "my-openai-model-gpt-5.4",
  "proactive_trigger_reason": ""
}
```

| 参数路径 | 类型 | 必填 | 说明 |
|---------|------|------|------|
| question | string | 否 | 单轮问题文本。会先进行 `trim` |
| messages | array<object> | 否 | 多轮消息列表，元素结构为 `{role, content}` |
| messages[].role | string | 是（当提供 messages 时） | 角色，仅允许 `user`、`assistant`，服务端会统一转为小写 |
| messages[].content | string | 是（当提供 messages 时） | 消息内容，不能为空字符串 |
| user_nick_name | string | 否 | 用户昵称，默认空字符串 |
| scope_id | string | 是 | 作用域 ID，必须与调用 `/construct_cache` 时使用的 `scope_id` 一致 |
| live_context | object | 否 | 当前直播间的实时上下文字段，适用于全行业 |
| live_context.loop_dialogue | object | 否 | 当前正在播放/最近播放的循环话术，结构为 `{id, timestamp}`；`id` 对应 `round_groups[].dialogues[].id` |
| live_context.location_dialogue | object | 否 | 当前触发的点位话术，结构为 `{id, timestamp}`；`id` 对应 `locations[].dialogues[].id` |
| live_context.interaction_guides | array<string> | 否 | 扣码互动引导话术列表，用于承载“想要看阳台的扣1”这类直播引导语 |
| model | string | 否 | 指定使用的 LLM 模型，默认 `my-openai-model-gpt-5.4` |
| proactive_trigger_reason | string | 否 | 主动提问触发原因。支持值：`followup_no_reply`（显式追问未回复）、`manual_trigger`/`manual`/`auto`/`invoke`/`proactive`/`room_silent`（主动提问/手动触发）；空字符串表示标准问答模式 |

#### 参数说明

**请求体验证规则**：

1. `question` 和 `messages` 二选一，不能同时为空，也不能同时传递。
2. 当仅传 `messages` 时，`messages` 中必须至少包含一条 `user` 消息。
3. `messages` 中角色仅允许 `user` 和 `assistant`，不合法的角色值或空内容会触发请求体验证失败。
4. `scope_id` 为必填字段，服务端会基于该字段读取对应缓存目录中的 `industry.json` 来确定当前缓存所属行业，因此 `/answer` 不再接受 `industry` 入参。
5. 若最后一条用户评论是纯表情串（例如 `[微笑][微笑]`），服务端会在本地预处理阶段直接归类为 `intent=其他` 并空回复，不进入大模型主链路。

**`live_context`**：

- `live_context` 为直播间实时上下文字段，适用于全行业。采用**话术级 id** 协议（区别于旧协议的组级 id），精度更细，能精确到单条话术。
- 当前结构如下：

```json
{
  "live_context": {
    "loop_dialogue": {
      "id": "",
      "timestamp": ""
    },
    "location_dialogue": {
      "id": "",
      "timestamp": ""
    },
    "interaction_guides": [
      "想要看阳台的扣1",
      "想要看客厅的扣2"
    ]
  }
}
```

- `loop_dialogue`：表示当前正在播放/最近播放的循环话术（主播按轮次脚本在讲的内容）；`id` 对应 `construct_cache` 入参中 `round_groups[].dialogues[].id`；`timestamp` 支持数字 epoch（秒/毫秒自动识别）、ISO 日期时间、`HH:MM:SS` 等格式。
- `location_dialogue`：表示当前触发的点位话术（观众进入直播间的某个点位/场景，主播针对性讲解）；`id` 对应 `construct_cache` 入参中 `locations[].dialogues[].id`；`timestamp` 格式同 `loop_dialogue`。
- `interaction_guides`：表示直播间当前生效的扣码互动引导话术列表，每个元素是一条原始引导语，例如 `想要看阳台的扣1`。
- 服务端会根据 `timestamp` 判断两路上下文的优先级：时间戳更新的一方优先生效。
- 该字段适用于全行业。对于小房子/小黄车商品转化链路，`loop_dialogue.id` 或 `location_dialogue.id` 如果绑定了商品信息，服务端会解析为当前商品上下文，供模型判断“这个链接/商品详情”等问题指向哪个商品。对于小风车留资链路，商品上下文不会对外透出商品 ID。
- 未来如需传递更多直播间实时信息，只需在 `live_context` 中继续增加新字段即可，无需改动 `/answer` 顶层结构。

**留资渠道策略（内部生成，不需要请求传参）**：

- `/answer` 会读取 `{cache_root}/{scope_id}/lead_capture_channel.json` 并生成 `lead_capture_policy`。
- 如果 `channels` 非空，服务端会为本次请求随机选择 1 个 `selected_channel`，回复中只允许使用该渠道词。
- 如果 `channels` 为空，服务端会默认使用 `关注主播`，不会回退为私信、小风车、扫码或点击下方链接。
- 同一次请求内的主调用和重试会复用同一个 `selected_channel`。
- `has_user_contact=true` 时仍然禁止再次索资，留资渠道策略只决定“需要留资时用哪个动作词”，不覆盖用户已留资状态。

### 响应参数

#### 成功响应

```json
{
  "code": 0,
  "msg": "",
  "err_details": "",
  "data": {
    "type": "产品咨询",
    "answer": "项目周边商业和学校配套都比较成熟，日常生活会比较方便。",
    "location": ""
  }
}
```

| 字段名 | 类型 | 说明 |
|--------|------|------|
| type | string | 回答类型，见下方"回答类型"说明 |
| answer | string | 回答内容 |
| location | string | 点位名称，当回答类型为"点位"时有值 |
| goods_id | string | 可选。仅小房子/小黄车这类商品转化链路在唯一命中商品时返回；小风车/非商品转化链路不返回 |
| matched_goods | object | 可选。仅商品转化链路命中商品时返回结构化商品命中结果 |
| matched_goods.matched | boolean | 是否命中商品 |
| matched_goods.source | string | 商品命中来源。`model_output` 表示模型结构化输出；`rule_fallback` 表示本地规则兜底 |
| matched_goods.goods_id | string | 可选。唯一命中商品时返回 |
| matched_goods.goods_ids | array<string> | 命中的商品 ID 列表 |
| matched_goods.goods | array<object> | 命中的商品列表，元素通常包含 `goods_id`、`item_number` 等字段 |
| matched_goods_validation | object | 可选。仅商品转化链路存在模型或规则命中时返回，用于调试模型命中与规则兜底是否一致 |
| matched_goods_validation.selected_source | string | 本次最终采用的商品来源，可能为 `model_output`、`rule_fallback`、`none` |
| matched_goods_validation.goods_output_allowed | boolean | 当前链路是否允许对外输出商品 ID。小房子/小黄车为 `true`，小风车/非商品转化链路为 `false` 且不会返回商品字段 |
| runtime_controls | object | 可选。运行时控制信号调试信息，包括转化策略、追问/留资/抗性/竞品等控制结果 |
| llm_metrics | object | 可选。大模型调用耗时与 token 统计信息 |

#### 商品字段返回规则

1. 商品字段只在 `conversion_policy.is_product_conversion=true` 的链路对外返回，即小房子/小黄车商品转化链路。
2. 小风车属于留资入口，不是商品入口；即使 `live_context.loop_dialogue/location_dialogue.id` 对应话术在缓存中绑定过商品，也不会在 `/answer` 响应中返回 `goods_id`、`matched_goods` 或 `runtime_controls.model_matched_goods`。
3. 商品链路中模型输出优先：如果模型已经明确返回唯一 `goods_id`，接口优先采用模型结果；如果模型未给出唯一商品，服务端再用本地规则兜底。
4. 本地规则兜底只覆盖确定性场景：用户明确问“x号链接/一号券”等时按 `goods_info.item_number` 命中；用户问“这个链接/商品详情/这个券”等泛化问题时，使用 `live_context` 解析出的当前商品上下文兜底。

#### 商品链路成功响应示例

```json
{
  "code": 0,
  "msg": "",
  "err_details": "",
  "data": {
    "type": "产品咨询",
    "answer": "这个1号链接是第五代瑞虎8豹款订金膨胀礼遇，1000元下订可抵11000元。",
    "location": "",
    "goods_id": "1866692928715804",
    "matched_goods": {
      "matched": true,
      "source": "model_output",
      "goods_id": "1866692928715804",
      "goods_ids": ["1866692928715804"],
      "goods": [
        {
          "goods_id": "1866692928715804"
        }
      ]
    },
    "matched_goods_validation": {
      "selected_source": "model_output",
      "model_matched": true,
      "rule_matched": true,
      "goods_output_allowed": true,
      "model_goods_ids": ["1866692928715804"],
      "rule_goods_ids": ["1866692928715804"],
      "selected_goods_ids": ["1866692928715804"],
      "rule_consistent": true
    }
  }
}
```

#### 小风车/非商品链路响应说明

小风车链路不会返回商品字段。典型响应只包含基础回答字段和可选调试字段：

```json
{
  "code": 0,
  "msg": "",
  "err_details": "",
  "data": {
    "type": "产品咨询",
    "answer": "您点击右下角小风车留下11位阿拉伯数字，我把详细报价和补贴明细发您。",
    "location": ""
  }
}
```

#### 回答类型（type 字段）

| 类型值 | 返回条件 | 示例场景 |
|--------|----------|---------|
| 闲聊 | 内部结果为 `ans_gut` | "你好"、"你是机器人吗" |
| 竞品 | 内部结果为 `ans_context`，且 `answer == "<竞品>"` | "隔壁楼盘和你们比怎么样" |
| 产品咨询 | 内部结果为普通 `ans_context` | "这个楼盘多少钱"、"周边配套怎么样" |
| 点位 | 内部结果为 `location` 且 `location` 非空 | "带我去看样板间" |
| 其他 | 内部结果为 `irrelevant`；此时 `answer`、`location` 会被清空 | 无法识别或与业务无关的问题 |

#### 失败响应

**缓存已过期**：

```json
{
  "code": 410,
  "msg": "The cache for scope_id: 684D0C4A-8B0E-454B-AE0D-237D36F1288E has been deprecated, please call construct_cache again!",
  "err_details": "scope_id=684D0C4A-8B0E-454B-AE0D-237D36F1288E cache files missing",
  "data": {
    "type": "",
    "answer": "",
    "location": ""
  }
}
```

**缓存行业元数据无效**：

```json
{
  "code": 410,
  "msg": "The cache for scope_id: 684D0C4A-8B0E-454B-AE0D-237D36F1288E has invalid industry metadata, please call construct_cache again!",
  "err_details": "Unsupported industry in 684D0C4A-8B0E-454B-AE0D-237D36F1288E/industry.json: education. Supported industries: ['real_estate', 'automotive']",
  "data": {
    "type": "",
    "answer": "",
    "location": ""
  }
}
```

**请求体校验失败（FastAPI 默认格式）**：

```json
{
  "detail": [
    {
      "type": "value_error",
      "loc": ["body"],
      "msg": "Value error, either question or messages must be provided",
      "input": {
        "scope_id": "684D0C4A-8B0E-454B-AE0D-237D36F1288E"
      }
    }
  ]
}
```

**服务器错误**：

```json
{
  "code": 500,
  "msg": "Internal server error",
  "err_details": "LLM service unavailable",
  "data": {
    "type": "",
    "answer": "",
    "location": ""
  }
}
```

### 错误码说明

| 错误码 | 说明 | 处理建议 |
|--------|------|---------|
| 0 | 成功 | - |
| 410 | 缓存已过期、缺失、完整性校验失败，或缓存中的行业元数据无效 | 重新调用 `/construct_cache` 构建缓存 |
| 422 | 请求体格式或字段校验失败 | 按照 `question/messages` 约束修正请求 |
| 500 | 服务内部错误 | 检查日志并修正参数后重试 |

### 请求示例

**单轮请求（最简模式）**：
```bash
curl -X POST "http://localhost:8001/answer" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "这个产品多少钱？",
    "scope_id": "684D0C4A-8B0E-454B-AE0D-237D36F1288E"
  }'
```

**多轮请求（只传 messages）**：
```bash
curl -X POST "http://localhost:8001/answer" \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "user", "content": "你好"},
      {"role": "assistant", "content": "你好，欢迎来到直播间"},
      {"role": "user", "content": "周边配套怎么样？"}
    ],
    "scope_id": "684D0C4A-8B0E-454B-AE0D-237D36F1288E"
  }'
```

**多轮请求（带直播实时上下文）**：
```bash
curl -X POST "http://localhost:8001/answer" \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "user", "content": "你好"},
      {"role": "assistant", "content": "你好，欢迎来到直播间"},
      {"role": "user", "content": "这车价格多少？"}
    ],
    "scope_id": "684D0C4A-8B0E-454B-AE0D-237D36F1288E",
    "user_nick_name": "张先生",
    "live_context": {
      "loop_dialogue": {
        "id": "round_dlg_001",
        "timestamp": 1719900000
      },
      "location_dialogue": {
        "id": "loc_dlg_005",
        "timestamp": 1719900010
      },
      "interaction_guides": ["想要了解价格扣1", "想要看内饰扣2"]
    }
  }'
```

**单轮请求（带直播实时上下文）**：
```bash
curl -X POST "http://localhost:8001/answer" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "这辆车多少钱？",
    "scope_id": "684D0C4A-8B0E-454B-AE0D-237D36F1288E",
    "live_context": {
      "loop_dialogue": {
        "id": "round_dlg_001",
        "timestamp": 1719900000
      },
      "location_dialogue": {
        "id": "loc_dlg_005",
        "timestamp": 1719900010
      }
    }
  }'
```

### 使用流程

1. 调用 `/construct_cache` 构建缓存
2. 轮询 `/get_cache_state` 直到状态为 `finished`
3. 调用 `/answer` 接口回答用户问题
4. 如果收到 `410` 错误，重新执行步骤 1

---

## 5. 健康检查接口

### 接口信息

- **接口路径**: `/` 或 `/health`
- **请求方式**: `GET`

### 接口描述

用于服务健康检查，返回服务状态。

### 请求参数

无

### 响应参数

```json
{
  "code": 0,
  "msg": "",
  "err_details": "",
  "data": {
    "status": "ok"
  }
}
```

### 请求示例

```bash
curl -X GET "http://localhost:8001/health"
```

---

## 6. 调试变量接口

### 接口信息

- **接口路径**: `/debug/vars`
- **请求方式**: `GET`

### 接口描述

用于 Kubernetes 探针检查的轻量级调试接口。

### 请求参数

无

### 响应参数

```json
{
  "code": 0,
  "msg": "",
  "err_details": "",
  "data": {
    "status": "ok",
    "service": "ai-live-rag"
  }
}
```

### 请求示例

```bash
curl -X GET "http://localhost:8001/debug/vars"
```

---

## 7. QQ 匹配调试发送接口

### 接口信息

- **接口路径**: `/debug/qq-match/send`
- **请求方式**: `POST`
- **Content-Type**: `application/json`
- **标签**: `debug`

### 接口描述

前端 QQ 匹配调试专用接口。该接口不会读取业务缓存，也不会自动组装 QQ 匹配 Prompt，而是直接使用请求体中的 `llm_request` 在常驻 FastAPI 进程内调用 `UnifiedClient`，用于验证指定模型、系统提示词、用户提示词、结构化输出参数和超时参数是否能正常完成一次 QQ 匹配模型调用。

接口会尝试从模型返回文本中解析 JSON 对象，并按 `matched_indices`、`indices`、`matched`、`ids` 的优先级读取命中序号，最后将序号归一为 `1` 到 `max_index` 范围内的唯一整数列表。

### 请求参数

#### 7.1 请求体结构

```json
{
  "llm_request": {
    "model": "qwen3-4b-instruct-2507",
    "system_prompt": "你是一个“QQ语义匹配器”，负责在用户最后一轮评论和候选 QA 的 question 之间做语义匹配。\n\n任务：\n1. 结合历史多轮对话，只用于补全最后一轮评论里的“这个 / 那个 / 它 / 还有呢”等指代。\n2. 只判断“最后一轮用户评论”和候选 question 在语义上是否相关：同一件事、同一属性、同一动作、同一限制条件、上下位关系、同一业务环节都算相关。\n3. 只比较 Q，不要使用也不要推断 A。\n4. 召回优先：宁可多返回一些可能相关的 question，也不要漏掉可能有用的 question。\n5. 如果最后一轮同时问多个点，返回所有相关 question 的序号。\n6. 允许返回泛化 Q 和具体 Q：例如用户问“置换补贴”，既可以返回“置换补贴 / 旧车置换”，也可以返回“优惠 / 福利 / 政策 / 活动”等可能承载相关口径的问题。\n7. 允许返回同一业务环节的相邻问题：例如用户问“票里包不包雪服雪板”，可以返回“套餐内包雪服雪板吗”，也可以返回“娱雪&滑雪票包含什么”等包含关系问题。\n8. 只有明显无关、跨主题、跨实体且无法帮助回答的问题，才不要返回。\n9. 返回序号按候选列表中的原始顺序排列，不要输出重复序号。\n10. 如果没有任何可能相关 question，返回空数组。\n\n只输出 JSON 对象，不要解释：\n{\"matched_indices\":[1,2]}",
    "user_prompt": "{\"conversation_history\":[],\"last_user_comment\":\"这车有优惠吗\",\"qa_questions\":[{\"index\":1,\"q\":\"这款车有什么优惠政策\"},{\"index\":2,\"q\":\"这款车续航是多少\"}]}",
    "max_tokens": 128,
    "temperature": 0,
    "top_p": 1,
    "response_format": {
      "type": "json_object"
    },
    "request_timeout_seconds": 10
  },
  "max_index": 10000,
  "timeout_ms": 10000
}
```

#### 7.2 system_prompt 完整内容

```text
你是一个“QQ语义匹配器”，负责在用户最后一轮评论和候选 QA 的 question 之间做语义匹配。

任务：
1. 结合历史多轮对话，只用于补全最后一轮评论里的“这个 / 那个 / 它 / 还有呢”等指代。
2. 只判断“最后一轮用户评论”和候选 question 在语义上是否相关：同一件事、同一属性、同一动作、同一限制条件、上下位关系、同一业务环节都算相关。
3. 只比较 Q，不要使用也不要推断 A。
4. 召回优先：宁可多返回一些可能相关的 question，也不要漏掉可能有用的 question。
5. 如果最后一轮同时问多个点，返回所有相关 question 的序号。
6. 允许返回泛化 Q 和具体 Q：例如用户问“置换补贴”，既可以返回“置换补贴 / 旧车置换”，也可以返回“优惠 / 福利 / 政策 / 活动”等可能承载相关口径的问题。
7. 允许返回同一业务环节的相邻问题：例如用户问“票里包不包雪服雪板”，可以返回“套餐内包雪服雪板吗”，也可以返回“娱雪&滑雪票包含什么”等包含关系问题。
8. 只有明显无关、跨主题、跨实体且无法帮助回答的问题，才不要返回。
9. 返回序号按候选列表中的原始顺序排列，不要输出重复序号。
10. 如果没有任何可能相关 question，返回空数组。

只输出 JSON 对象，不要解释：
{"matched_indices":[1,2]}
```

#### 7.3 user_prompt 构造规则

`/debug/qq-match/send` 调试接口本身不会自动构造 `user_prompt`，调用方需要按 QQ 匹配正常链路的输入结构自行构造，并作为字符串写入 `llm_request.user_prompt`。推荐构造为一个 JSON 对象字符串，包含以下三个字段：

```json
{
  "conversation_history": [
    {
      "role": "user",
      "content": "这车空间怎么样"
    },
    {
      "role": "assistant",
      "content": "这款车家用空间比较宽敞，后排和后备箱都够日常使用。"
    }
  ],
  "last_user_comment": "那它有置换补贴吗",
  "qa_questions": [
    {
      "index": 1,
      "q": "这款车有什么优惠政策"
    },
    {
      "index": 2,
      "q": "支持旧车置换或置换补贴吗"
    },
    {
      "index": 3,
      "q": "这款车后排空间怎么样"
    }
  ]
}
```

字段说明：

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| conversation_history | array<object> | 是 | 历史多轮对话，只用于帮助模型补全最后一轮评论里的指代关系，例如“这个 / 那个 / 它 / 还有呢”。如果最后一条消息就是用户最新评论，则这里放最新评论之前的历史消息 |
| conversation_history[].role | string | 是 | 角色，建议只传 `user` 或 `assistant` |
| conversation_history[].content | string | 是 | 历史消息内容，建议传非空字符串 |
| last_user_comment | string | 是 | 最后一轮用户评论，也是 QQ 匹配真正要拿来和候选 QA question 比较的文本 |
| qa_questions | array<object> | 是 | 候选 QA 问题列表。这里只放 question，不放 answer |
| qa_questions[].index | int | 是 | 候选问题序号，从 `1` 开始连续编号。模型返回的 `matched_indices` 就引用这个序号 |
| qa_questions[].q | string | 是 | 候选 QA 的 question 文本 |

构造细节建议与服务端正常链路保持一致：

1. `messages` 先做标准化：只保留非空 `content`，`role` 只使用 `user/assistant`。
2. `last_user_comment` 取标准化消息中最后一条非空 `user` 消息。
3. 如果标准化消息最后一条就是 `user`，`conversation_history` 取最后一条之前的消息；否则取完整标准化消息。
4. `qa_questions` 只从候选 QA 中提取非空 `question`，不要把 `answer` 放入 `user_prompt`。
5. `qa_questions[].index` 是压缩后的候选问题序号，只给有效 question 编号；空 question 不参与编号。
6. 最终传入 `llm_request.user_prompt` 时，需要把上面的 JSON 对象序列化成字符串。实际请求体中可以让前端 JSON 序列化工具自动转义换行和引号。

序列化后的 `llm_request.user_prompt` 示例：

```json
"{\"conversation_history\":[{\"role\":\"user\",\"content\":\"这车空间怎么样\"},{\"role\":\"assistant\",\"content\":\"这款车家用空间比较宽敞，后排和后备箱都够日常使用。\"}],\"last_user_comment\":\"那它有置换补贴吗\",\"qa_questions\":[{\"index\":1,\"q\":\"这款车有什么优惠政策\"},{\"index\":2,\"q\":\"支持旧车置换或置换补贴吗\"},{\"index\":3,\"q\":\"这款车后排空间怎么样\"}]}"
```

#### 7.4 参数详细说明

| 参数路径 | 类型 | 必填 | 默认值 | 说明 |
|---------|------|------|--------|------|
| - | llm_request | object | 是 | 实际要发送给大模型网关的请求参数对象。必须是 JSON object |
| llm_request.model | string | 是 | - | 模型名称。服务端会调用 `normalize_model_name` 校验模型是否在已注册模型白名单中；空字符串或未支持模型会返回失败 |
| llm_request.system_prompt | string | 否 | `""` | 系统提示词。服务端会先 `trim`；为空时以 `None` 传入 `MemoryManager`。QQ 匹配调试建议使用上方完整提示词 |
| llm_request.user_prompt | string | 是 | - | 用户提示词。服务端会先 `trim`，不能为空。QQ 匹配调试场景建议按上方规则传入包含 `conversation_history`、`last_user_comment`、`qa_questions` 的 JSON 对象字符串 |
| llm_request.max_tokens | int | 否 | `128` | 模型最大输出 token 数。服务端会转成整数，并限制在 `16-1024` 范围内 |
| llm_request.temperature | number | 否 | `0.0` | 模型温度参数。传入时会转成 `float`；未传时使用 `0.0` |
| llm_request.top_p | number | 否 | `null` | 模型 `top_p` 参数。传入时会转成 `float`；未传时不下发该参数 |
| llm_request.response_format | object | 否 | `null` | 结构化输出约束。只有当该字段是 object 时才会透传给模型网关；常用值为 `{"type":"json_object"}` |
| llm_request.request_timeout_seconds | number | 否 | `null` | 本次模型请求超时时间，单位秒。优先级高于顶层 `timeout_ms` |
| max_index | int | 否 | `10000` | 命中序号最大合法值。模型返回的命中序号小于 `1`、大于 `max_index` 或重复时，会被过滤 |
| timeout_ms | number | 否 | `null` | 兼容前端毫秒级超时字段。仅当 `llm_request.request_timeout_seconds` 未传时生效，服务端会按 `max(1, int(timeout_ms / 1000))` 转成秒 |

#### 7.5 请求校验与转换规则

1. 请求体必须是 JSON object，否则返回 `code=500`。
2. `llm_request` 必须存在且必须是 object，否则返回 `code=500`。
3. `llm_request.model` 必须是已注册模型名称，且大小写需要与服务端模型白名单一致。
4. `llm_request.user_prompt` 不能为空字符串；该接口不会自动生成 QQ 匹配 Prompt。
5. `max_tokens` 会被限制到 `16-1024`，例如传 `1` 会按 `16` 发送，传 `4096` 会按 `1024` 发送。
6. `request_timeout_seconds` 优先级高于 `timeout_ms`；两者都不传时，不设置本次调用的额外超时。
7. `response_format` 只有 object 类型会被透传；字符串、数组、数字等类型会被忽略。
8. 除上述字段外，其他顶层字段不会参与模型调用。

#### 7.6 模型返回解析规则

模型返回后，接口会执行以下解析：

1. 从模型响应的 `choices[0].message.content` 中提取文本内容。
2. 尝试把文本解析为 JSON object；如果模型包了一层 JSON 代码块，服务端会做兼容解析。
3. 按优先级读取命中序号字段：`matched_indices` -> `indices` -> `matched` -> `ids`。
4. 将命中序号转成整数，并过滤非法值、越界值和重复值。
5. 将最终命中序号写入响应 `data.matched_indices`。

### 响应参数

#### 成功响应

```json
{
  "code": 0,
  "msg": "",
  "err_details": "",
  "data": {
    "model": "qwen3-4b-instruct-2507",
    "provider": "mytepro",
    "matched_indices": [1],
    "parsed": {
      "matched_indices": [1]
    },
    "raw_content": "{\"matched_indices\":[1]}",
    "response": {
      "choices": [
        {
          "message": {
            "role": "assistant",
            "content": "{\"matched_indices\":[1]}"
          }
        }
      ]
    },
    "model_call_latency_ms": 235.42,
    "outbound_llm_request": {
      "model": "qwen3-4b-instruct-2507",
      "temperature": 0.0,
      "max_tokens": 128,
      "top_p": 1.0,
      "response_format": {
        "type": "json_object"
      },
      "request_timeout_seconds": 10.0,
      "system_prompt": "你是一个“QQ语义匹配器”，负责在用户最后一轮评论和候选 QA 的 question 之间做语义匹配。\n\n任务：\n1. 结合历史多轮对话，只用于补全最后一轮评论里的“这个 / 那个 / 它 / 还有呢”等指代。\n2. 只判断“最后一轮用户评论”和候选 question 在语义上是否相关：同一件事、同一属性、同一动作、同一限制条件、上下位关系、同一业务环节都算相关。\n3. 只比较 Q，不要使用也不要推断 A。\n4. 召回优先：宁可多返回一些可能相关的 question，也不要漏掉可能有用的 question。\n5. 如果最后一轮同时问多个点，返回所有相关 question 的序号。\n6. 允许返回泛化 Q 和具体 Q：例如用户问“置换补贴”，既可以返回“置换补贴 / 旧车置换”，也可以返回“优惠 / 福利 / 政策 / 活动”等可能承载相关口径的问题。\n7. 允许返回同一业务环节的相邻问题：例如用户问“票里包不包雪服雪板”，可以返回“套餐内包雪服雪板吗”，也可以返回“娱雪&滑雪票包含什么”等包含关系问题。\n8. 只有明显无关、跨主题、跨实体且无法帮助回答的问题，才不要返回。\n9. 返回序号按候选列表中的原始顺序排列，不要输出重复序号。\n10. 如果没有任何可能相关 question，返回空数组。\n\n只输出 JSON 对象，不要解释：\n{\"matched_indices\":[1,2]}",
      "user_prompt": "{\"conversation_history\":[],\"last_user_comment\":\"这车有优惠吗\",\"qa_questions\":[{\"index\":1,\"q\":\"这款车有什么优惠政策\"},{\"index\":2,\"q\":\"这款车续航是多少\"}]}"
    }
  }
}
```

| 字段名 | 类型 | 说明 |
|--------|------|------|
| model | string | 归一并校验后的模型名称 |
| provider | string | 模型所属供应商标识，来自服务端模型映射表 |
| matched_indices | array<int> | 从模型输出中解析并归一后的命中序号 |
| parsed | object | 从 `raw_content` 中解析出的 JSON object。解析失败时为空对象 |
| raw_content | string | 模型原始文本输出 |
| response | object | 模型网关原始响应体，便于前端调试模型返回结构 |
| model_call_latency_ms | number | 本次模型调用耗时，单位毫秒 |
| outbound_llm_request | object | 服务端实际下发给模型网关的关键参数快照，包含归一后的 `max_tokens`、`temperature`、`top_p`、`response_format`、`request_timeout_seconds` 等 |

#### 失败响应

```json
{
  "code": 500,
  "msg": "debug qq match failed",
  "err_details": "ValueError: llm_request.user_prompt must not be empty",
  "data": null
}
```

### 错误码说明

| 错误码 | 说明 | 常见原因 |
|--------|------|----------|
| 0 | 成功 | 模型调用完成，且接口完成返回解析 |
| 500 | 调试调用失败 | 请求体不是 JSON object、缺少 `llm_request`、`user_prompt` 为空、模型名不支持、数字字段无法转换、模型网关调用失败等 |

### 请求示例

```bash
curl -X POST "http://localhost:8001/debug/qq-match/send" \
  -H "Content-Type: application/json" \
  -d '{
    "llm_request": {
      "model": "qwen3-4b-instruct-2507",
      "system_prompt": "你是一个“QQ语义匹配器”，负责在用户最后一轮评论和候选 QA 的 question 之间做语义匹配。\n\n任务：\n1. 结合历史多轮对话，只用于补全最后一轮评论里的“这个 / 那个 / 它 / 还有呢”等指代。\n2. 只判断“最后一轮用户评论”和候选 question 在语义上是否相关：同一件事、同一属性、同一动作、同一限制条件、上下位关系、同一业务环节都算相关。\n3. 只比较 Q，不要使用也不要推断 A。\n4. 召回优先：宁可多返回一些可能相关的 question，也不要漏掉可能有用的 question。\n5. 如果最后一轮同时问多个点，返回所有相关 question 的序号。\n6. 允许返回泛化 Q 和具体 Q：例如用户问“置换补贴”，既可以返回“置换补贴 / 旧车置换”，也可以返回“优惠 / 福利 / 政策 / 活动”等可能承载相关口径的问题。\n7. 允许返回同一业务环节的相邻问题：例如用户问“票里包不包雪服雪板”，可以返回“套餐内包雪服雪板吗”，也可以返回“娱雪&滑雪票包含什么”等包含关系问题。\n8. 只有明显无关、跨主题、跨实体且无法帮助回答的问题，才不要返回。\n9. 返回序号按候选列表中的原始顺序排列，不要输出重复序号。\n10. 如果没有任何可能相关 question，返回空数组。\n\n只输出 JSON 对象，不要解释：\n{\"matched_indices\":[1,2]}",
      "user_prompt": "{\"conversation_history\":[],\"last_user_comment\":\"这车有优惠吗\",\"qa_questions\":[{\"index\":1,\"q\":\"这款车有什么优惠政策\"},{\"index\":2,\"q\":\"这款车续航是多少\"}]}",
      "max_tokens": 128,
      "temperature": 0,
      "top_p": 1,
      "response_format": {
        "type": "json_object"
      },
      "request_timeout_seconds": 10
    },
    "max_index": 10000
  }'
```

---

## 8. 指标接口

### 接口信息

- **接口路径**: `/metrics`
- **请求方式**: `GET`

### 接口描述

提供 Prometheus 格式的指标输出，用于监控。

### 请求参数

无

### 响应参数

```
ai_live_rag_up 1
```

### 请求示例

```bash
curl -X GET "http://localhost:8001/metrics"
```

---

## 9. 批量更新缓存接口

### 接口信息

- **接口路径**: `/update_cache`
- **请求方式**: `POST`
- **Content-Type**: `application/json`

### 接口描述

用于基于历史缓存数据执行批量重建。服务端会对每个目标 `scope_id` 执行以下步骤：

1. 读取 `{cache_root}/{scope_id}/original_params.json`
2. 还原 `construct_cache` 入参，并补齐本次请求指定的 `industry` 与目标 `scope_id`
3. 基于有效重建 payload 做 Redis 去重；命中已完成记录时标记为 `skipped`
4. 未命中时删除 `{cache_root}/{scope_id}` 目录
5. 调用对应行业的 `construct_cache` 完整重建缓存

支持以下三种更新模式：

- 指定单个 `scope_id`
- 指定多个 `scope_id`（`scope_id` 数组或 `scope_ids`）
- `update_all=true` 全量更新

### 请求参数

#### 8.1 请求体结构（示例：按列表更新）

```json
{
  "scope_ids": [
    "0E48626E-8BD6-4C91-8002-73273CD453EF",
    "4FFC8ACA-C322-4524-AC41-61E221881082"
  ],
  "industry": "real_estate",
  "cache_root": "/nas/.cache",
  "max_concurrency": 5
}
```

#### 8.2 参数详细说明

| 参数路径 | 类型 | 必填 | 默认值 | 说明 |
|---------|------|------|--------|------|
| scope_id | string / array | 否 | - | 单个 scope_id，或 scope_id 字符串数组。`update_all=false` 时，与 `scope_ids` 二选一至少提供一个 |
| scope_ids | array | 否 | `[]` | scope_id 列表；与 `scope_id` 可同时传，服务端会合并去重 |
| update_all | bool | 否 | `false` | 是否全量更新；`true` 时忽略 `scope_id/scope_ids`，自动扫描 `cache_root` |
| industry | string | 否 | `real_estate` | 行业标识，必须为已注册行业（如 `real_estate`、`automotive`） |
| cache_root | string | 否 | `/nas/.cache` | 缓存根目录 |
| max_concurrency | int | 否 | `5` | 并发重建数，取值范围 `1-50` |

#### 8.3 目标 scope 选择规则

1. `update_all=true`：扫描 `cache_root` 下所有看起来像缓存 scope 的子目录作为目标。
2. `update_all=false`：使用请求中提供的 `scope_id/scope_ids`（合并去重）作为目标。
3. 若指定的某个 scope 目录不存在，或缺失/无法解析 `original_params.json`，该 scope 会在结果中标记为 `failed`，但不会影响其他 scope 执行。

### 响应参数

#### 成功响应（包含部分失败场景）

```json
{
  "code": 0,
  "msg": "",
  "err_details": "",
  "data": {
    "cache_root": "/nas/.cache",
    "industry": "real_estate",
    "update_all": false,
    "requested_scope_ids": [
      "0E48626E-8BD6-4C91-8002-73273CD453EF",
      "4FFC8ACA-C322-4524-AC41-61E221881082"
    ],
    "target_scope_ids": [
      "0E48626E-8BD6-4C91-8002-73273CD453EF",
      "4FFC8ACA-C322-4524-AC41-61E221881082"
    ],
    "max_concurrency": 5,
    "total": 2,
    "processed_count": 2,
    "success_count": 1,
    "skipped_count": 0,
    "failed_count": 1,
    "results": [
      {
        "index": 1,
        "scope_id": "0E48626E-8BD6-4C91-8002-73273CD453EF",
        "status": "success",
        "error": "",
        "skip_reason": "",
        "duration_ms": 1912
      },
      {
        "index": 2,
        "scope_id": "4FFC8ACA-C322-4524-AC41-61E221881082",
        "status": "failed",
        "error": "scope_id=4FFC8ACA-C322-4524-AC41-61E221881082 缺少 original_params.json；请先执行一次完整的 construct_cache 重建，再调用 update_cache",
        "skip_reason": "",
        "duration_ms": 3
      }
    ],
    "elapsed_seconds": 1.934
  }
}
```

#### data 字段说明

| 字段 | 类型 | 说明 |
|------|------|------|
| cache_root | string | 本次执行使用的缓存根目录 |
| industry | string | 本次执行使用的行业 |
| update_all | bool | 是否为全量更新 |
| requested_scope_ids | array | 用户请求中提供的 scope_id（合并去重后） |
| target_scope_ids | array | 本次实际执行的 scope_id 列表 |
| max_concurrency | int | 实际并发数 |
| total | int | 目标 scope 总数 |
| processed_count | int | 已处理 scope 数 |
| success_count | int | 成功数量 |
| skipped_count | int | Redis 去重跳过数量 |
| failed_count | int | 失败数量 |
| results | array | 每个 scope 的执行结果 |
| elapsed_seconds | number | 总耗时（秒） |

#### results[] 字段说明

| 字段 | 类型 | 说明 |
|------|------|------|
| index | int | 执行序号（从 1 开始） |
| scope_id | string | 目标 scope_id |
| status | string | `success`、`skipped` 或 `failed` |
| error | string | 错误信息（成功时为空字符串） |
| skip_reason | string | 跳过原因，例如 `already_processed_in_redis` |
| duration_ms | int | 单个 scope 耗时（毫秒） |

### 错误码说明

| 错误码 | 说明 |
|--------|------|
| 0 | 接口调用成功（注意：可能存在部分 scope 失败，请结合 `failed_count` 判断） |
| 400 | 行业不支持（`industry` 非注册行业） |
| 422 | 请求体校验失败（如未提供 scope 参数且 `update_all=false`、并发数越界等） |
| 500 | 服务端执行异常 |

### 请求示例

#### 示例 1：更新单个 scope

```bash
curl -X POST "http://localhost:8001/update_cache" \
  -H "Content-Type: application/json" \
  -d '{
    "scope_id": "0E48626E-8BD6-4C91-8002-73273CD453EF",
    "industry": "real_estate",
    "cache_root": "/nas/.cache",
    "max_concurrency": 5
  }'
```

#### 示例 2：更新 scope 列表

```bash
curl -X POST "http://localhost:8001/update_cache" \
  -H "Content-Type: application/json" \
  -d '{
    "scope_ids": [
      "0E48626E-8BD6-4C91-8002-73273CD453EF",
      "4FFC8ACA-C322-4524-AC41-61E221881082"
    ],
    "industry": "real_estate",
    "cache_root": "/nas/.cache",
    "max_concurrency": 5
  }'
```

#### 示例 3：全量更新

```bash
curl -X POST "http://localhost:8001/update_cache" \
  -H "Content-Type: application/json" \
  -d '{
    "update_all": true,
    "industry": "real_estate",
    "cache_root": "/nas/.cache",
    "max_concurrency": 5
  }'
```

---

## 附录

### A. 完整请求示例（construct_cache）

```json
{
  "scope_id": "684D0C4A-8B0E-454B-AE0D-237D36F1288E",
  "live_subjects": "运营主体：四季花园、测试",
  "base_dialogue": [
    {
      "id": "a0c573c4-a58d-42fc-b4fa-565743809c4a",
      "type": 1,
      "content": "这是开场话术",
      "need_rewrite": 1
    },
    {
      "id": "d050656b-43c2-446b-afae-14f7b8fc7aa5",
      "type": 2,
      "content": "这是下播话术",
      "need_rewrite": 1
    },
    {
      "id": "fb7c0e53-952d-478b-8027-6e8ce4f795ec",
      "type": 3,
      "content": "这是异常兜底话术",
      "need_rewrite": 2
    },
    {
      "id": "983031b3-bc78-4483-8811-3ff3327e434f",
      "type": 4,
      "content": "这是点位前往话术",
      "need_rewrite": 1
    },
    {
      "id": "a7edd8d9-92ea-4713-88ff-695bd0b56601",
      "type": 5,
      "content": "这是点位等待话术",
      "need_rewrite": 1
    },
    {
      "id": "e039d246-8803-4dcf-9376-be4912b63db3",
      "type": 6,
      "content": "这是互动兜底话术1",
      "need_rewrite": 1
    },
    {
      "id": "0e2b4c19-0eb9-41c1-a747-d00da2b7c744",
      "type": 6,
      "content": "这是互动兜底话术2",
      "need_rewrite": 1
    }
  ],
  "round_groups": [
    {
      "id": "1e18030e-3dc7-4887-9540-9d70ded23309",
      "name": "循环1",
      "dialogues": [
        {
          "id": "c2df54c5-8d9e-433d-9397-02a251619bf8",
          "type": 7,
          "content": "循环话术1",
          "need_rewrite": 1
        },
        {
          "id": "2340f785-9efc-4b9c-bed0-c05d7ce2c895",
          "type": 7,
          "content": "循环话术2",
          "need_rewrite": 1
        }
      ]
    },
    {
      "id": "f1ac50fa-c7ce-4af5-8ce2-345ce87f6686",
      "name": "循环2",
      "dialogues": [
        {
          "id": "77be124d-4614-44e8-bf5e-2d2fe8c3c488",
          "type": 7,
          "content": "循环话术3",
          "need_rewrite": 1
        },
        {
          "id": "aacecd39-92b4-4be8-959c-67a41850b692",
          "type": 7,
          "content": "循环话术4",
          "need_rewrite": 1
        }
      ]
    }
  ],
  "locations": [
    {
      "id": "da372193-2c02-4639-97f1-67f5cc2646c0",
      "name": "点位1",
      "trigger_words": "触发词1,触发词2",
      "dialogues": [
        {
          "id": "f57ba116-522c-4944-9963-0cbf81d738d8",
          "type": 9,
          "content": "点位话术1.1",
          "need_rewrite": 1
        },
        {
          "id": "66a0632f-070e-410b-8b2a-352d70658f2f",
          "type": 9,
          "content": "点位话术1.2",
          "need_rewrite": 1
        }
      ]
    },
    {
      "id": "bab34146-9d30-41e8-9a64-2d3127ea56df",
      "name": "点位2",
      "trigger_words": "触发词21,触发词22",
      "dialogues": [
        {
          "id": "2a07acbf-686b-41bf-a442-3e9f28c9c497",
          "type": 9,
          "content": "点位话术2.1",
          "need_rewrite": 1
        },
        {
          "id": "cd7d3378-5823-4ee3-911c-e932b56c6728",
          "type": 9,
          "content": "点位话术2.2",
          "need_rewrite": 1
        }
      ]
    }
  ],
  "qa_groups": [
    {
      "id": "4dfb6562-8dfd-4b89-ad77-80c48186dd91",
      "name": "QA分组1",
      "dialogues": [
        {
          "id": "7a37dda9-425d-413d-b2a5-41f78f9111be",
          "question": "QA问题1",
          "answer": "QA答案1",
          "need_rewrite": 1
        },
        {
          "id": "81a65d37-8fd7-4446-b810-7d270b24dd23",
          "question": "QA问题2",
          "answer": "QA答案2",
          "need_rewrite": 1
        }
      ]
    },
    {
      "id": "c9989ceb-4921-4e47-a7b9-4fa3afad4af1",
      "name": "QA分组2",
      "dialogues": [
        {
          "id": "4e4f525e-3477-42ce-8854-568931ab9a86",
          "question": "QA问题3",
          "answer": "QA答案3",
          "need_rewrite": 1
        },
        {
          "id": "e7f9f7d7-119d-4789-949d-30c71c25d0a2",
          "question": "QA问题4",
          "answer": "QA答案4",
          "need_rewrite": 1
        }
      ]
    }
  ]
}
```

### B. 错误码汇总

| 错误码 | 说明 | 处理建议 |
|--------|------|---------|
| 0 | 成功 | - |
| 400 | 请求参数错误 | 检查请求参数格式和必填字段，或检查industry参数是否为支持的行业 |
| 404 | 资源不存在 | 检查 job_id 或 scope_id 是否正确 |
| 410 | 缓存已过期 | 重新调用 `/construct_cache` 构建缓存 |
| 500 | 服务器内部错误 | 检查服务器日志，稍后重试 |

### C. 常见问题

#### Q1: 为什么需要先调用 `/construct_cache`？

A: `/answer` 接口需要依赖已构建的缓存数据，缓存包含了压缩后的话术、QA问答等信息。如果缓存不存在或已过期，需要重新构建。

#### Q2: `/construct_cache` 需要多长时间？

A: 平均超过 5 秒，具体时间取决于数据量和服务器性能。建议使用异步模式，通过轮询 `/get_cache_state` 获取状态。

#### Q3: 缓存会过期吗？

A: 缓存数据存储在本地文件系统中，不会自动过期。但如果调用 `/construct_cache` 时传入的 `scope_id` 相同但数据不同，会重新构建缓存。

#### Q4: 如何判断回答是否来自QA匹配？

A: 如果回答类型为"产品咨询"，且答案与缓存中的严格 QA（`strict_qa.json`）完全一致，则大概率是严格 QA 命中结果。

#### Q5: 支持并发请求吗？

A: 支持，多个客户端可以同时调用 `/answer` 接口，只要它们使用相同的 `scope_id` 且缓存已构建。

### D. 版本历史

| 版本 | 日期 | 说明 |
|------|------|------|
| 1.4.3 | 2026-06-07 | 更新留资渠道缓存说明：`/construct_cache` 生成 `lead_capture_channel.json`，`/answer` 内部生成 `lead_capture_policy`；渠道非空随机选 1 个，渠道为空默认使用 `关注主播` |
| 1.4.2 | 2026-06-04 | 更新 `/answer` 接口文档：补充 `live_context.interaction_guides` 字段定义与示例，并说明纯表情评论（如 `[微笑][微笑]`）会在本地预处理阶段直接归类为 `其他` |
| 1.4.1 | 2026-04-28 | 更新缓存构建说明：补充汽车行业 `sell_point.json` 按车型分组的落盘结构；修正 `/update_cache` 为基于 `original_params.json` 重放构建，并补充 `skipped_count` / `skip_reason` 说明 |
| 1.4.0 | 2026-04-27 | 更新 `/construct_cache` 接口说明，补充 `industry` 按行业选择缓存构建分支的规则，以及 `industry.json`、`original_params.json` 元数据文件说明；更新 `/answer` 接口定义，新增 `live_context` 字段及其字段说明，请求示例改为基于直播间实时上下文进行问答 |
| 1.3.0 | 2026-04-24 | 更新 `/construct_cache` 接口，添加 `industry` 必填参数并在生产环境验证行业一致性；更新 `/answer` 接口，标记 `industry` 参数不再需要传递；新增保存用户原始参数到 `original_params.json` 文件的功能；预留门店行业知识库接入扩展空间 |
| 1.2.0 | 2026-03-27 | 新增 `/update_cache` 接口文档，支持按 scope 或全量并发重建缓存 |
| 1.1.0 | 2026-03-24 | 更新 `/answer` 接口文档，补充 `messages` 多轮入参、`prompt_branch`、错误码与返回类型映射 |
| 1.0.0 | 2026-01-13 | 初始版本 |

---

## 联系方式

如有问题或建议，请联系开发团队。
