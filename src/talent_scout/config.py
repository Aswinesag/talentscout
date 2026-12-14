# ruff: noqa: E402
from dotenv import load_dotenv

load_dotenv(override=True)

from functools import lru_cache
from typing import Literal

from pydantic import (
    Field,
    HttpUrl,
    SecretStr,
    model_validator,
)
from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict,
)


class Settings(BaseSettings):
    """Centralized, validated TalentScout configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "TalentScout"

    app_env: Literal[
        "development",
        "testing",
        "production",
    ] = "development"

    log_level: Literal[
        "DEBUG",
        "INFO",
        "WARNING",
        "ERROR",
        "CRITICAL",
    ] = "INFO"

    # Groq LLM
    llm_provider: Literal["groq"] = "groq"

    groq_api_key: SecretStr = SecretStr("")

    groq_model: str = "openai/gpt-oss-120b"

    llm_max_retries: int = Field(
        default=2,
        ge=0,
        le=5,
    )

    llm_timeout_seconds: int = Field(
        default=60,
        ge=5,
        le=300,
    )

    # Adzuna
    adzuna_app_id: SecretStr = SecretStr("")
    adzuna_app_key: SecretStr = SecretStr("")

    adzuna_base_url: HttpUrl = HttpUrl("https://api.adzuna.com/v1/api")

    # Search
    search_lookback_days: int = Field(
        default=30,
        ge=1,
        le=90,
    )

    search_target_postings: int = Field(
        default=250,
        ge=1,
        le=1000,
    )

    search_min_postings: int = Field(
        default=50,
        ge=1,
    )

    search_max_postings: int = Field(
        default=400,
        ge=1,
        le=1000,
    )

    search_max_retries: int = Field(
        default=2,
        ge=0,
        le=2,
    )

    search_max_tool_calls: int = Field(
        default=30,
        ge=1,
        le=100,
    )

    # Human-in-the-loop
    max_clarification_rounds: int = Field(
        default=2,
        ge=1,
        le=5,
    )

    enable_plan_approval: bool = False

    # HTTP
    http_timeout_seconds: int = Field(
        default=20,
        ge=1,
        le=120,
    )

    http_max_retries: int = Field(
        default=3,
        ge=0,
        le=5,
    )

    # Analysis
    batch_size: int = Field(
        default=25,
        ge=1,
        le=200,
    )

    max_parallel_batches: int = Field(
        default=3,
        ge=1,
        le=10,
    )

    # Phase 2.1: Relevance inference controls
    relevance_model: str = ""

    # Hybrid model specialization: task-specific analytical models.
    # When unset, each task inherits the existing effective model
    # allocation (skills and synthesis follow the relevance model
    # chain, preserving legacy behavior exactly).
    skill_model: str = ""

    synthesis_model: str = ""

    relevance_batch_size: int = Field(
        default=5,
        ge=1,
        le=20,
    )

    relevance_max_batch_characters: int = Field(
        default=18000,
        ge=5000,
        le=60000,
    )

    relevance_max_model_calls: int = Field(
        default=80,
        ge=1,
        le=500,
    )

    relevance_max_attempts: int = Field(
        default=2,
        ge=1,
        le=3,
    )

    # Phase 2.2: Inference reliability

    relevance_tokens_per_minute: int = Field(
        default=6000,
        ge=1000,
        le=8000,
    )

    relevance_requests_per_minute: int = Field(
        default=20,
        ge=1,
        le=30,
    )

    relevance_max_wait_seconds: float = Field(
        default=120.0,
        ge=0,
        le=600,
    )

    relevance_output_token_reserve: int = Field(
        default=1800,
        ge=256,
        le=4000,
    )

    relevance_schema_token_reserve: int = Field(
        default=1200,
        ge=256,
        le=3000,
    )

    # Phase 3: Skills intelligence
    skill_batch_size: int = Field(
        default=2,
        ge=1,
        le=10,
    )

    skill_max_batch_characters: int = Field(
        default=6000,
        ge=1000,
        le=30000,
    )

    skill_max_model_calls: int = Field(
        default=120,
        ge=1,
        le=500,
    )

    skill_max_attempts: int = Field(
        default=2,
        ge=1,
        le=3,
    )

    # Persistence
    checkpoint_db_path: str = "artifacts/checkpoints.sqlite"

    # Phase 5C: durable assessment recovery
    enable_durable_recovery: bool = False

    checkpoint_root: str = "artifacts/checkpoints"

    # Phase 5.2A: token reconciliation policy
    inference_reconciliation_mode: Literal[
        "conservative",
        "buffered_actual",
    ] = "conservative"

    inference_reconciliation_margin: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
    )

    inference_min_charge_ratio: float = Field(
        default=0.70,
        ge=0.5,
        le=1.0,
    )

    # Phase 5.2B: task-specific reservation calibration.
    # Output values must keep every configured batch size
    # inside the fixed per-task output budget.
    relevance_schema_reserve: int = Field(
        default=900,
        ge=256,
        le=4000,
    )

    relevance_base_output_reserve: int = Field(
        default=256,
        ge=64,
        le=2000,
    )

    relevance_output_reserve_per_posting: int = Field(
        default=450,
        ge=100,
        le=2000,
    )

    skills_schema_reserve: int = Field(
        default=750,
        ge=256,
        le=4000,
    )

    skills_base_output_reserve: int = Field(
        default=256,
        ge=64,
        le=2000,
    )

    skills_output_reserve_per_posting: int = Field(
        default=400,
        ge=100,
        le=2000,
    )

    synthesis_schema_reserve: int = Field(
        default=400,
        ge=128,
        le=2000,
    )

    synthesis_base_output_reserve: int = Field(
        default=768,
        ge=256,
        le=4000,
    )

    @model_validator(mode="after")
    def validate_search_limits(self) -> "Settings":
        if not (
            self.search_min_postings
            <= self.search_target_postings
            <= self.search_max_postings
        ):
            raise ValueError(
                "Search limits must satisfy: minimum <= target <= maximum."
            )

        return self

    def validate_jobs_credentials(self) -> None:
        if not self.adzuna_app_id.get_secret_value().strip():
            raise ValueError("ADZUNA_APP_ID is missing.")

        if not self.adzuna_app_key.get_secret_value().strip():
            raise ValueError("ADZUNA_APP_KEY is missing.")

    def validate_llm_credentials(self) -> None:
        if not self.groq_api_key.get_secret_value().strip():
            raise ValueError("GROQ_API_KEY is missing.")

        if not self.groq_model.strip():
            raise ValueError("GROQ_MODEL is missing.")

        for field, resolved in self.effective_model_allocation().items():
            if not resolved.strip():
                raise ValueError(f"Resolved model for {field} is empty.")

    # ------------------------------------------------------------------
    # Task-specific model resolution (hybrid specialization)
    #
    # Legacy behavior is preserved exactly: RELEVANCE_MODEL falls
    # back to GROQ_MODEL, and skill extraction plus report synthesis
    # historically reused the relevance model. The new optional
    # SKILL_MODEL and SYNTHESIS_MODEL settings override only their
    # own task; when unset they inherit the existing effective
    # allocation.
    # ------------------------------------------------------------------

    def resolved_relevance_model(self) -> str:
        """Relevance assessment model identifier."""

        return self.relevance_model.strip() or self.groq_model.strip()

    def resolved_skill_model(self) -> str:
        """Skill extraction model identifier."""

        return (
            self.skill_model.strip()
            or self.relevance_model.strip()
            or self.groq_model.strip()
        )

    def resolved_synthesis_model(self) -> str:
        """Report synthesis model identifier.

        Synthesis inherits the orchestration model, never the
        relevance model.
        """

        return self.synthesis_model.strip() or self.groq_model.strip()

    def effective_model_allocation(self) -> dict[str, str]:
        """Sanitized task-to-model allocation for this configuration.

        Credential values are never included; the mapping contains
        only provider model identifiers.
        """

        return {
            "orchestration": self.groq_model.strip(),
            "relevance": self.resolved_relevance_model(),
            "skills": self.resolved_skill_model(),
            "synthesis": self.resolved_synthesis_model(),
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached application settings."""
    return Settings()
