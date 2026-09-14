# AI Live RAG 多行业架构设计文档

## 1. 架构概述

### 1.1 设计目标

1. **解耦通用模块**：将通用的API模型、接口定义从 `main.py` 中分离出来
2. **支持多行业扩展**：通过抽象基类和工厂模式，轻松添加新行业
3. **统一接口规范**：所有行业遵循相同的接口规范，便于维护和扩展
4. **参数传递完整**：确保 `colloquial_probability` 等参数在整个链路中正确传递

### 1.2 目录结构

```
ai-live-rag/
├── common/                    # 通用模块
│   ├── models/               # 通用数据模型
│   │   ├── __init__.py
│   │   └── api_models.py    # API请求/响应模型
│   ├── interfaces/           # 抽象接口定义
│   │   ├── __init__.py
│   │   └── base_agent.py    # 行业Agent基类
│   └── factory/             # 工厂模式实现
│       ├── __init__.py
│       └── industry_factory.py  # 行业工厂类
├── industries/               # 行业模块
│   ├── real_estate/          # 房地产行业
│   │   ├── agents/
│   │   ├── prompts/
│   │   ├── industry_agent.py  # 房地产行业代理
│   │   └── __init__.py      # 自动注册到工厂
│   └── automotive/           # 汽车行业
│       ├── agents/
│       ├── prompts/
│       ├── industry_agent.py  # 汽车行业代理
│       └── __init__.py      # 自动注册到工厂
└── main.py                  # 主入口（简化版）
```

## 2. 核心组件说明

### 2.1 通用模型 (common/models)

#### ApiResponse
统一的API响应格式，所有接口共享：
```python
{
    "code": 0,          # 0表示成功，否则为错误码
    "msg": "",          # 错误信息（成功时为空字符串）
    "err_details": "",  # 详细错误信息，用于排查问题
    "data": {...}       # 各接口自定义的响应数据
}
```

#### AnswerRequest
/answer 接口的请求体，支持多行业：
```python
{
    "question": "用户问题",
    "scope_id": "项目ID",
    "user_nick_name": "用户昵称",
    "live_context": {
        "loop_dialogue": {"id": "", "timestamp": ""},
        "location_dialogue": {"id": "", "timestamp": ""},
        "interaction_guides": []
    },
    "model": "my-openai-model-gpt-5.4"
}
```

#### ConstructCacheRequest
/construct_cache 接口的请求体，通用结构：
```python
{
    "industry": "real_estate",  # 可选，默认为 real_estate
    # 其他字段：各行业特定的数据载荷
}
```

### 2.2 抽象接口 (common/interfaces)

#### BaseCompressionAgent
压缩代理的抽象基类：
```python
class BaseCompressionAgent(ABC):
    @abstractmethod
    async def construct_cache(self, payload: Dict[str, Any]) -> None:
        pass
```

#### BaseAnswerAgent
回答代理的抽象基类：
```python
class BaseAnswerAgent(ABC):
    @abstractmethod
    async def run_async(
        self,
        *,
        question: str,
        data_id: str,
        enable_colloquial: bool = True,
        colloquial_probability: float = 0.1,
    ) -> Dict[str, Any]:
        pass
```

#### BaseIndustryAgent
行业代理的抽象基类：
```python
class BaseIndustryAgent(ABC):
    @abstractmethod
    def get_compression_agent(self) -> BaseCompressionAgent:
        pass

    @abstractmethod
    def get_answer_agent(self) -> BaseAnswerAgent:
        pass

    @property
    @abstractmethod
    def industry_name(self) -> str:
        pass
```

### 2.3 行业工厂 (common/factory)

#### IndustryFactory
使用单例模式和工厂模式管理行业代理：
```python
# 注册行业
IndustryFactory.register("real_estate", RealEstateIndustryAgent)

# 获取行业代理
industry_agent = IndustryFactory.get_industry_agent("real_estate")

# 列出所有行业
industries = IndustryFactory.list_industries()

# 检查行业是否已注册
is_registered = IndustryFactory.is_industry_registered("real_estate")
```

## 3. 行业模块实现

### 3.1 房地产行业 (industries/real_estate)

#### RealEstateIndustryAgent
房地产行业代理，实现 `BaseIndustryAgent` 接口：
```python
class RealEstateIndustryAgent(BaseIndustryAgent):
    def get_compression_agent(self) -> CompressionAgent:
        return CompressionAgent(cache_root=self._cache_root)

    def get_answer_agent(self) -> AnswerAgent:
        return AnswerAgent(cache_root=self._cache_root)

    @property
    def industry_name(self) -> str:
        return "real_estate"
```

#### 自动注册
在 `industries/real_estate/__init__.py` 中自动注册：
```python
from .industry_agent import RealEstateIndustryAgent
from common.factory.industry_factory import IndustryFactory

IndustryFactory.register("real_estate", RealEstateIndustryAgent)
```

### 3.2 汽车行业 (industries/automotive)

#### AutomotiveIndustryAgent
汽车行业代理，实现 `BaseIndustryAgent` 接口：
```python
class AutomotiveIndustryAgent(BaseIndustryAgent):
    def get_compression_agent(self) -> CompressionAgent:
        return CompressionAgent(cache_root=self._cache_root)

    def get_answer_agent(self) -> AnswerAgent:
        return AnswerAgent(cache_root=self._cache_root)

    @property
    def industry_name(self) -> str:
        return "automotive"
```

#### 自动注册
在 `industries/automotive/__init__.py` 中自动注册：
```python
from .industry_agent import IndustryAgent
from common.factory.industry_factory import IndustryFactory

IndustryFactory.register("automotive", AutomotiveIndustryAgent)
```

## 4. API 接口说明

### 4.1 /industries (GET)
列出所有支持的行业：
```bash
GET /industries
```

响应：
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

### 4.2 /construct_cache (POST)
构建缓存，支持多行业：
```bash
POST /construct_cache
Content-Type: application/json

{
    "industry": "real_estate",  // 可选，默认为 "real_estate"
    "scope_id": "...",
    "live_subjects": "...",
    // 其他行业特定字段
}
```

响应：
```json
{
    "code": 0,
    "msg": "",
    "err_details": "",
    "data": {
        "job_id": "uuid"
    }
}
```

### 4.3 /answer (POST)
回答问题，支持多行业：
```bash
POST /answer
Content-Type: application/json

{
    "question": "用户问题",
    "scope_id": "项目ID",
    "user_nick_name": "用户昵称",
    "live_context": {
        "loop_dialogue": {"id": "", "timestamp": ""},
        "location_dialogue": {"id": "", "timestamp": ""},
        "interaction_guides": []
    },
    "model": "my-openai-model-gpt-5.4"
}
```

响应：
```json
{
    "code": 0,
    "msg": "",
    "err_details": "",
    "data": {
        "type": "产品咨询",
        "answer": "回答内容",
        "location": "",
        "goods_id": "商品转化链路唯一命中商品时返回，可选",
        "matched_goods": "商品转化链路命中商品时返回，可选"
    }
}
```

说明：`/answer` 不再通过请求体 `industry` 选择行业，行业来源是 `{cache_root}/{scope_id}/industry.json`。`goods_id` 与 `matched_goods` 仅小房子/小黄车商品转化链路返回；小风车留资链路不会返回商品字段。

## 5. 添加新行业步骤

### 步骤 1：创建行业目录结构
```bash
mkdir -p industries/new_industry/{agents,prompts,models,services}
```

### 步骤 2：实现行业代理
创建 `industries/new_industry/industry_agent.py`：
```python
from common.interfaces.base_agent import BaseIndustryAgent
from .agents.CompressionAgent import CompressionAgent
from .agents.AnswerAgent import AnswerAgent

class NewIndustryAgent(BaseIndustryAgent):
    def __init__(self, cache_root: str = ".cache"):
        self._cache_root = cache_root
        self._compression_agent = None
        self._answer_agent = None

    def get_compression_agent(self) -> CompressionAgent:
        if self._compression_agent is None:
            self._compression_agent = CompressionAgent(cache_root=self._cache_root)
        return self._compression_agent

    def get_answer_agent(self) -> AnswerAgent:
        if self._answer_agent is None:
            self._answer_agent = AnswerAgent(cache_root=self._cache_root)
        return self._answer_agent

    @property
    def industry_name(self) -> str:
        return "new_industry"
```

### 步骤 3：实现具体的 Agent
创建 `industries/new_industry/agents/CompressionAgent.py` 和 `AnswerAgent.py`，继承对应的基类。

### 步骤 4：自动注册到工厂
在 `industries/new_industry/__init__.py` 中：
```python
from .industry_agent import NewIndustryAgent
from common.factory.industry_factory import IndustryFactory

IndustryFactory.register("new_industry", NewIndustryAgent)
```

### 步骤 5：在 industries/__init__.py 中导入
```python
from . import new_industry
```

## 6. 参数传递链路验证

### colloquial_probability 参数传递链路

1. **客户端** → 发送 `colloquial_probability=0.4`
2. **API接口** → `AnswerRequest` 接收参数 ✅
3. **IndustryFactory** → 获取对应行业的 AnswerAgent ✅
4. **AnswerAgent** → 调用 `run_async` 传递参数 ✅
5. **agent_utils** → 调用 `ans_full_text_fc` 传递参数 ✅
6. **gene_prompts** → print 输出 `0.4` ✅

## 7. 公共模块 vs 行业特定模块

### 公共模块（common/）
- ✅ **API模型**：ApiResponse, AnswerRequest, ConstructCacheRequest
- ✅ **抽象接口**：BaseCompressionAgent, BaseAnswerAgent, BaseIndustryAgent
- ✅ **工厂模式**：IndustryFactory
- ✅ **LLM网关**：UnifiedClient, MemoryManager
- ✅ **工具函数**：verify_cache_integrity, getRedisSetting

### 行业特定模块（industries/{industry}/）
- ✅ **具体实现**：各行业的 CompressionAgent, AnswerAgent
- ✅ **行业提示词**：各行业特定的 prompt 模板
- ✅ **行业数据转换**：各行业特定的数据处理逻辑
- ✅ **行业配置**：各行业特定的配置参数

## 8. 优势总结

1. **解耦性**：通用模块与行业逻辑分离，便于维护
2. **扩展性**：添加新行业只需实现接口并注册，无需修改核心代码
3. **一致性**：所有行业遵循相同的接口规范，降低学习成本
4. **可测试性**：每个行业模块可独立测试
5. **参数完整性**：确保参数在整个链路中正确传递
6. **错误处理**：统一的错误处理和响应格式
