"""Coleta de dados publicos do Instagram (@huol_ufrn) via Instagram Graph API oficial."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from src.config import Settings

GRAPH_BASE = "https://graph.facebook.com/v21.0"

TEMPLATE_COMMENTS_COLUMNS = ["id_post", "autor", "data", "texto", "curtidas"]


def fetch_huol_posts(
    settings: Settings,
    max_posts: int = 100,
    page_size: int = 25,
) -> dict[str, Any]:
    """Busca perfil e publicacoes recentes do @huol_ufrn via business_discovery com paginacao."""
    if not settings.ig_access_token or not settings.ig_user_id:
        raise ValueError("IG_ACCESS_TOKEN e IG_USER_ID sao obrigatorios para coleta na Graph API.")

    target = settings.ig_target_username
    fields = (
        f"business_discovery.username({target})"
        "{id,username,name,biography,followers_count,follows_count,media_count,"
        f"media.limit({page_size})"
        "{id,caption,media_type,timestamp,like_count,comments_count,permalink}}"
    )
    resp = requests.get(
        f"{GRAPH_BASE}/{settings.ig_user_id}",
        params={"fields": fields, "access_token": settings.ig_access_token},
        timeout=30,
    )
    resp.raise_for_status()
    payload = resp.json()
    bd = payload.get("business_discovery", {})
    media_block = bd.get("media", {})
    posts: list[dict[str, Any]] = list(media_block.get("data", []))
    after_cursor = media_block.get("paging", {}).get("cursors", {}).get("after")

    while after_cursor and len(posts) < max_posts:
        next_fields = (
            f"business_discovery.username({target})"
            f"{{media.after({after_cursor}).limit({page_size})"
            "{id,caption,media_type,timestamp,like_count,comments_count,permalink}}"
        )
        next_resp = requests.get(
            f"{GRAPH_BASE}/{settings.ig_user_id}",
            params={"fields": next_fields, "access_token": settings.ig_access_token},
            timeout=30,
        )
        if next_resp.status_code != 200:
            break
        next_bd = next_resp.json().get("business_discovery", {})
        next_media = next_bd.get("media", {})
        batch = next_media.get("data", [])
        if not batch:
            break
        posts.extend(batch)
        after_cursor = next_media.get("paging", {}).get("cursors", {}).get("after")

    posts = posts[:max_posts]
    profile = {
        "id": bd.get("id"),
        "username": bd.get("username"),
        "name": bd.get("name"),
        "biography": bd.get("biography"),
        "followers_count": bd.get("followers_count"),
        "follows_count": bd.get("follows_count"),
        "media_count": bd.get("media_count"),
        "collected_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    return {
        "profile": profile,
        "posts": posts,
        "api_notes": {
            "comments_endpoint_limitation": (
                "Instagram Graph API (#100) bloqueia leitura de texto/autor de comentarios "
                "de contas de terceiros via business_discovery e /{media_id}/comments."
            )
        },
    }


def ensure_comments_template(data_dir: Path) -> Path:
    """Garante existencia do template CSV para comentarios publicos coletados manualmente."""
    data_dir.mkdir(parents=True, exist_ok=True)
    template_path = data_dir / "instagram_comments_template.csv"
    if not template_path.exists():
        with template_path.open("w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.writer(fh, delimiter=";")
            writer.writerow(TEMPLATE_COMMENTS_COLUMNS)
            writer.writerow([
                "18123075073767881",
                "exemplo_usuario",
                "2026-11-30",
                "Excelente atendimento da equipe de enfermagem do HUOL!",
                "5",
            ])
    return template_path


def run_instagram_collection(settings: Settings, max_posts: int = 100) -> Path:
    """Executa coleta oficial e salva JSON bruto em data/raw/instagram_huol_raw.json."""
    settings.raw_dir.mkdir(parents=True, exist_ok=True)
    ensure_comments_template(settings.data_dir)
    raw_payload = fetch_huol_posts(settings, max_posts=max_posts)
    out_path = settings.raw_dir / "instagram_huol_raw.json"
    out_path.write_text(json.dumps(raw_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path
