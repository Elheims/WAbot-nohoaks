import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default)


def _flag(name: str, default: str) -> bool:
    """On/off switch; panels may store booleans as 1/0 or true/false."""
    return _env(name, default).strip().lower() in ("1", "true", "yes", "on")


def _float_or_none(name: str) -> float | None:
    value = os.environ.get(name, "").strip()
    return float(value) if value else None


@dataclass(frozen=True)
class Settings:
    wa_mode: str = _env("WA_MODE", "fake")
    wa_access_token: str = _env("WA_ACCESS_TOKEN")
    wa_phone_number_id: str = _env("WA_PHONE_NUMBER_ID")
    wa_app_secret: str = _env("WA_APP_SECRET")
    wa_verify_token: str = _env("WA_VERIFY_TOKEN", "change-me")
    wa_graph_version: str = _env("WA_GRAPH_VERSION", "v23.0")

    db_path: str = _env("DB_PATH", "data/bot.db")
    phone_hash_salt: str = _env("PHONE_HASH_SALT", "change-me")

    # Protects /dashboard API and /metrics. Leave empty only on localhost.
    admin_token: str = _env("ADMIN_TOKEN")

    inline_worker: bool = _flag("INLINE_WORKER", "1")
    ingest_interval_min: int = int(_env("INGEST_INTERVAL_MIN", "60"))

    # tfidf | embedding | hybrid (see antihoax/matching.py)
    matcher: str = _env("MATCHER", "hybrid")
    # Leave empty to use the tuned defaults for the chosen matcher (classifier.THRESHOLDS)
    match_strong: float | None = _float_or_none("MATCH_STRONG")
    match_weak: float | None = _float_or_none("MATCH_WEAK")
    # Same-claim check (claimcheck.py): confirm the top matches really make the
    # fact-checked claim before giving a verdict. Empty = tuned defaults.
    claim_check: bool = _flag("CLAIM_CHECK", "1")
    claim_floor: float | None = _float_or_none("CLAIM_FLOOR")
    claim_same_min: float | None = _float_or_none("CLAIM_SAME_MIN")
    claim_bypass: float | None = _float_or_none("CLAIM_BYPASS")
    verdict_cache_hours: int = int(_env("VERDICT_CACHE_HOURS", "24"))

    # --- Anti-Timpa Vision API (OpenRouter / OpenAI-compatible) ---------------
    vision_base_url: str = _env("VISION_BASE_URL", "https://openrouter.ai/api/v1")
    vision_api_key: str = _env("VISION_API_KEY")
    vision_model: str = _env("VISION_MODEL", "google/gemini-4-hydrogen")
    vision_daily_limit: int = int(_env("VISION_DAILY_LIMIT", "50"))
    # Optional public WhatsApp Channel link shown on the /cek web checker
    wa_channel_url: str = _env("WA_CHANNEL_URL")
    # Behind a reverse proxy or tunnel (nginx, ngrok, Cloudflare), set TRUST_PROXY=1 so the
    # public rate limit sees each visitor's address instead of the proxy's. Leave it off
    # when the server is reached directly: the header would then be the visitor's to fake.
    trust_proxy: bool = _flag("TRUST_PROXY", "0")


settings = Settings()
