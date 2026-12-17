
from pathlib import Path
from functools import lru_cache
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[2]


class Setting(BaseSettings):
    # LLM
    open_api_key: str = Field(validation_alias=AliasChoices("OPEN_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY"))
    base_url: str = Field(validation_alias=AliasChoices("BASE_URL", "DEEPSEEK_BASE_URL"))
    model_name: str = Field(validation_alias=AliasChoices("MODEL_NAME", "PRIMARY_MODEL"))
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    # LangSmith
    langsmith_api_key: str
    langsmith_tracing: bool = True
    langsmith_project: str
    #database
    supabase_database_url: str 
    supabase_collection_name: str 
    # Basic settings
    app_env: str = "development"
    log_level: str = "INFO"
    rate_limit: str = "20/minute"
    max_retries: int = 3
    delete_hour: int = 48
    num_articles_pre_sources: int = 50
    min_words_per_articles: int = 300
    internal_api_key: str = ""
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )
    
    @property
    def is_production(self) -> bool:
        return self.app_env == "production"
    
@lru_cache
def get_settings() -> Setting:
    return Setting()
