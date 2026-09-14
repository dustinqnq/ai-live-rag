import os, time, requests, hashlib
from pathlib import Path

# Apollo 应用名。会被拼进 /configfiles/json/{AppName}/{GO_ENV}/application，
# 所以配置中心里必须选择同一个应用 `ai-live-rag` 才能被这里读取到。
AppName = "ai-live-rag"

# Apollo 配置缓存。默认一个进程生命周期内只拉一次，避免每次请求都访问配置中心。
# 需要强制刷新时，各 get*Setting 方法可以传 use_fresh=True。
apolloConfig = None
_DOTENV_LOADED = False


def _load_project_dotenv_once() -> None:
    """本地开发环境下的 .env 兜底加载。

    线上环境会直接注入真实环境变量，这里不参与。
    本地调试经常只在项目根目录放一份 .env，所以这里做一次性补载，
    但不会覆盖已经显式 export 的变量。
    """
    global _DOTENV_LOADED
    if _DOTENV_LOADED:
        return

    dotenv_path = Path(__file__).resolve().parents[2] / ".env"
    _DOTENV_LOADED = True
    if not dotenv_path.exists():
        return

    try:
        lines = dotenv_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return

    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        name, value = line.split("=", 1)
        key = name.strip()
        if not key:
            continue
        normalized = value.strip().strip("\"'")
        if normalized:
            os.environ.setdefault(key, normalized)


def signature(timestamp, uri, secret):
    """生成 Apollo OpenAPI 鉴权签名。

    当部署环境配置了 APOLLO_ACCESSKEY_SECRET 时，Apollo 要求请求头带上
    `Authorization: Apollo {AppName}:{signature}`。
    """
    import hmac
    import base64

    string_to_sign = '' + timestamp + '\n' + uri
    hmac_code = hmac.new(secret.encode(), string_to_sign.encode(), hashlib.sha1).digest()
    return base64.b64encode(hmac_code).decode()


class VisionProxySetting:
    """VisionProxy.* 配置。

    Apollo 示例：
    - VisionProxy.AzureEndPoint -> cfg.AzureEndPoint
    - VisionProxy.ApiBase -> cfg.ApiBase
    - VisionProxy.LangfuseHost -> cfg.LangfuseHost
    """
    AzureEndPoint: str
    OpenaiApiKey: str
    AzureApiVersion: str
    LangfusePK: str
    LangfuseSK: str
    LangfuseHost: str
    ApiBase: str
    ApiKey: str
    ApiSecret: str


class RedisSetting:
    """Redis.* 配置，字段名与 Apollo key 的后半段保持一致。"""
    Host: str
    Port: int
    Password: str
    MaxActive: int
    Db: int

class GatewaySetting:
    """Gateway.* 配置。"""
    InnerHost: str


class AnswerSetting:
    """Answer.* 配置，放 /answer 业务链路自己的开关。

    例如 Apollo 中配置：
    - Answer.QaQqMatchEnabled = 1

    会被 getConfig('Answer', cfg) 映射成：
    - cfg.QaQqMatchEnabled == "1"
    """
    QaQqMatchEnabled: str


def getVisionProxySetting(use_fresh: bool = False) -> VisionProxySetting:
    """读取 VisionProxy.* 配置。"""
    cfg = VisionProxySetting()
    getConfig('VisionProxy', cfg, use_fresh)
    return cfg


def getRedisSetting(use_fresh: bool = False) -> RedisSetting:
    """
    Load Redis settings from Apollo config (or environment overrides).

    Mirrors the `RedisSetting` structure used in the legacy `redis_ref` module,
    but uses this file's `AppName` ("ai-live-rag") and config loader.
    """
    cfg = RedisSetting()
    getConfig('Redis', cfg, use_fresh)
    return cfg


def getGatewaySetting(use_fresh: bool = False) -> GatewaySetting:
    """读取 Gateway.* 配置。"""
    cfg = GatewaySetting()
    getConfig('Gateway', cfg, use_fresh)
    return cfg


def getAnswerSetting(use_fresh: bool = False) -> AnswerSetting:
    """读取 Answer.* 配置。

    当前用于 /answer 链路的 Apollo 功能开关，例如 Answer.QaQqMatchEnabled。
    """
    cfg = AnswerSetting()
    getConfig('Answer', cfg, use_fresh)
    return cfg


def getConfig(prefix: str, cfg: any, use_fresh: bool = False):
    """按 Apollo key 前缀填充配置对象。

    映射规则：
    - Apollo key `VisionProxy.ApiBase` + prefix `VisionProxy`
      会写入 `cfg.ApiBase`
    - Apollo key `Answer.QaQqMatchEnabled` + prefix `Answer`
      会写入 `cfg.QaQqMatchEnabled`

    覆盖规则：
    - 先读取 Apollo 配置；
    - 如果进程环境里存在完整 key（例如 `VisionProxy.ApiBase`），则用环境值覆盖 Apollo 值；
    - 注意这里的环境覆盖要求 key 名包含前缀，不是 `ApiBase` 这种短名。
    """
    config = initConfig(use_fresh)
    if config is None:
        return
    cfgData = {}
    for key in config.keys():
        key = str(key)
        if not key.startswith(prefix):
            continue

        full_prefix = prefix + "."
        cfgKey = key[len(full_prefix):] if key.startswith(full_prefix) else key
        cfgData[cfgKey] = config.get(key)

        value_from_env = os.environ.get(key)
        if value_from_env is not None:
            cfgData[cfgKey] = value_from_env
    cfg.__dict__.update(cfgData)


def initConfig(use_fresh: bool = False):
    """初始化并缓存 Apollo application 配置。

    读取流程：
    1. 先加载项目根目录 .env，作为本地开发兜底；
    2. 从 APOLLO_META_SERVER_URL 找 Apollo 地址；
    3. 用 GO_ENV 选择命名空间环境，默认 dev；
    4. 如果配置 APOLLO_ACCESSKEY_SECRET，则带签名请求；
    5. 成功后缓存到全局 apolloConfig。
    """
    global apolloConfig

    _load_project_dotenv_once()

    if use_fresh or apolloConfig is None:
        host = os.getenv("APOLLO_META_SERVER_URL")
        if not host:
            return

        url = "/configfiles/json/{}/{}/application".format(AppName, os.getenv("GO_ENV", "dev"))
        timestamp = str(int(round(time.time() * 1000)))
        headers = {'Timestamp': timestamp}
        secret = os.getenv("APOLLO_ACCESSKEY_SECRET", "")
        if secret != "":
            headers['Authorization'] = 'Apollo ' + AppName + ':' + signature(timestamp, url, secret)
        resp = requests.get(host + url, headers=headers)
        if resp.status_code != 200:
            raise ValueError(resp.reason)

        # 请求成功
        apolloConfig = dict(resp.json())
    return apolloConfig
