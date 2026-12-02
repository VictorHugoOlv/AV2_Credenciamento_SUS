"""Configuracoes centralizadas do projeto (suporta .env local e Streamlit secrets)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")


def _get_secret(key: str, default: str = "") -> str:
    val = os.getenv(key, "").strip()
    if val:
        return val
    try:
        import streamlit as st

        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return default


@dataclass(frozen=True)
class Settings:
    """Parametros de conexao e diretorios do pipeline."""

    root_dir: Path = ROOT_DIR
    data_dir: Path = ROOT_DIR / "data"
    raw_dir: Path = ROOT_DIR / "data" / "raw"
    silver_dir: Path = ROOT_DIR / "data" / "silver"
    gold_dir: Path = ROOT_DIR / "data" / "gold"

    ig_access_token: str = ""
    ig_user_id: str = ""
    ig_target_username: str = "huol_ufrn"

    supabase_url: str = ""
    supabase_service_role_key: str = ""
    supabase_db_url: str = ""

    @classmethod
    def load(cls) -> "Settings":
        return cls(
            ig_access_token=_get_secret("IG_ACCESS_TOKEN"),
            ig_user_id=_get_secret("IG_USER_ID"),
            ig_target_username=_get_secret("IG_TARGET_USERNAME", "huol_ufrn"),
            supabase_url=_get_secret("SUPABASE_URL").rstrip("/"),
            supabase_service_role_key=_get_secret("SUPABASE_SERVICE_ROLE_KEY"),
            supabase_db_url=_get_secret("SUPABASE_DB_URL"),
        )


BUCKETS = ("bronze", "silver", "gold")
