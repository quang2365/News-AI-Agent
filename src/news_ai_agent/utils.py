from sqlalchemy import create_engine, text
from news_ai_agent.config import get_settings


def get_engine():
    return create_engine(get_settings().supabase_database_url, pool_pre_ping=True)
