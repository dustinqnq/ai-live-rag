import os
import logging
from pathlib import Path

try:
    from ..utils import getVisionProxySetting
except ImportError:
    from utils import getVisionProxySetting


_LANGFUSE_ENV_KEYS = {
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
    "LANGFUSE_BASE_URL",
    "LANGFUSE_HOST",
}


def _load_local_langfuse_env() -> None:
    """Best-effort local .env loading for Langfuse settings."""
    env_path = Path(".env")
    if not env_path.exists():
        return

    try:
        lines = env_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return

    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key not in _LANGFUSE_ENV_KEYS or os.getenv(key):
            continue
        value = value.strip().strip('"').strip("'")
        if value:
            os.environ[key] = value


def _mask_secret(value: str) -> str:
    """Mask a secret key, showing only first 8 and last 4 characters."""
    if not value or len(value) <= 12:
        return "***"
    return f"{value[:8]}...{value[-4:]}"


def _mask_url(url: str) -> str:
    """Mask URL password/credentials in connection strings."""
    if not url:
        return "not_set"
    import re
    match = re.match(r"(https?://[^:]+:[^@]+@)?(.+)", url)
    if match and match.group(1):
        return f"{match.group(1).replace(match.group(1)[match.group(1).find(':')+1:match.group(1).find('@')], '***')}@{match.group(2)}"
    return url


def configure_langfuse_env() -> None:
    """Populate Langfuse SDK env vars from VisionProxy settings when available."""
    _load_local_langfuse_env()
    cfg = getVisionProxySetting()

    env_public_key = os.getenv("LANGFUSE_PUBLIC_KEY")
    env_secret_key = os.getenv("LANGFUSE_SECRET_KEY")
    env_base_url = os.getenv("LANGFUSE_BASE_URL") or os.getenv("LANGFUSE_HOST")

    public_key = getattr(cfg, "LangfusePK", None)
    secret_key = getattr(cfg, "LangfuseSK", None)
    base_url = (
        getattr(cfg, "LangfuseBaseUrl", None)
        or getattr(cfg, "LangfuseHost", None)
    )

    go_env = os.getenv("GO_ENV", "dev")

    # Auto-correct production URL if it points to test environment
    test_hosts = {"https://test-langfuse.myscrm.cn", "https://test-chatbi-langfuse.myscrm.cn"}
    if go_env == "prod" and base_url in test_hosts:
        logging.getLogger(__name__).warning(
            "[Langfuse] Detected test URL in prod environment, auto-correcting to https://langfuse.myscrm.cn"
        )
        base_url = "https://langfuse.myscrm.cn"

    # Use Apollo config but DON'T overwrite if already set in environment
    if public_key and not env_public_key:
        os.environ["LANGFUSE_PUBLIC_KEY"] = public_key
    if secret_key and not env_secret_key:
        os.environ["LANGFUSE_SECRET_KEY"] = secret_key
    if base_url and not env_base_url:
        os.environ["LANGFUSE_BASE_URL"] = base_url
        os.environ["LANGFUSE_HOST"] = base_url

    # Determine final values for logging
    final_public_key = os.getenv("LANGFUSE_PUBLIC_KEY")
    final_secret_key = os.getenv("LANGFUSE_SECRET_KEY")
    final_base_url = os.getenv("LANGFUSE_BASE_URL") or os.getenv("LANGFUSE_HOST")

    logger = logging.getLogger(__name__)
    if go_env == "prod":
        logger.info(
            "[Langfuse] PROD env configured - "
            "GO_ENV=%s, "
            "public_key=%s, "
            "secret_key=%s, "
            "base_url=%s",
            go_env,
            _mask_secret(final_public_key) if final_public_key else "not_set",
            _mask_secret(final_secret_key) if final_secret_key else "not_set",
            _mask_url(final_base_url) if final_base_url else "not_set",
        )
    else:
        logger.info(
            "[Langfuse] env configured GO_ENV=%s public_key_set=%s secret_key_set=%s base_url=%s",
            go_env,
            bool(final_public_key),
            bool(final_secret_key),
            final_base_url,
        )
