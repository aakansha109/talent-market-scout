"""Application configuration and Gemini model-tiering settings."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Environment-backed settings for Talent Market Scout."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_fast_model: str = Field(default="gemini-3.5-flash-lite", alias="GEMINI_FAST_MODEL")
    gemini_synth_model: str = Field(default="gemini-3.8-flash", alias="GEMINI_SYNTH_MODEL")
    gemini_fallback_model: str = Field(default="gemini-3.5-flash-lite", alias="GEMINI_FALLBACK_MODEL")

    adzuna_app_id: str = Field(default="", alias="ADZUNA_APP_ID")
    adzuna_app_key: str = Field(default="", alias="ADZUNA_APP_KEY")

    default_country: str = Field(default="in", alias="DEFAULT_COUNTRY")
    default_currency: str = Field(default="INR", alias="DEFAULT_CURRENCY")
    allowed_origins: str = Field(
        default="http://localhost:3000,http://127.0.0.1:3000",
        alias="ALLOWED_ORIGINS",
    )

    # Agent tuning parameters
    min_postings_threshold: int = 10
    max_broaden_retries: int = 2
    batch_size: int = 40
    max_postings_cap: int = 600
    adzuna_timeout_seconds: float = 15.0

    @property
    def cors_origins(self) -> list[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
