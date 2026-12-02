"""Camada Bronze: ingestao dos CSVs brutos do SUS e coleta oficial do Instagram para o Supabase Storage."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from unidecode import unidecode

from src.config import Settings
from src.instagram_collector import ensure_comments_template, run_instagram_collection
from src.supabase_client import SupabaseClient


def _sanitize_storage_key(filename: str) -> str:
    """Converte nomes com acentos/espacos/parenteses em chaves seguras para Storage S3."""
    stem = Path(filename).stem
    suffix = Path(filename).suffix.lower() or ".csv"
    clean = re.sub(r"[^a-zA-Z0-9._-]+", "_", unidecode(stem)).strip("_").lower()
    clean = re.sub(r"_+", "_", clean)
    if clean.endswith(".csv") and suffix == ".csv":
        return clean
    return f"{clean}{suffix}"


def find_root_sus_csvs(root_dir: Path) -> list[Path]:
    """Localiza os CSVs de internacoes hospitalares na raiz ou em data/raw/sus."""
    root_files = sorted(root_dir.glob("06. Internações Hospitalares*.csv*"))
    if root_files:
        return root_files
    raw_sus_dir = root_dir / "data" / "raw" / "sus"
    return sorted(raw_sus_dir.glob("*.csv*"))


def run_bronze(
    settings: Settings | None = None,
    client: SupabaseClient | None = None,
    max_ig_posts: int = 100,
    skip_instagram_api: bool = False,
) -> dict[str, object]:
    """Executa ingestao Bronze local e upload para o bucket 'bronze' no Supabase."""
    settings = settings or Settings.load()
    client = client or SupabaseClient(settings)

    raw_sus_dir = settings.raw_dir / "sus"
    raw_sus_dir.mkdir(parents=True, exist_ok=True)
    ensure_comments_template(settings.data_dir)

    created_buckets = client.ensure_buckets()

    sus_files = find_root_sus_csvs(settings.root_dir)
    if not sus_files:
        raise FileNotFoundError("Nenhum arquivo CSV do SUS encontrado.")

    uploaded_files: list[str] = []
    for src_path in sus_files:
        dest_path = raw_sus_dir / src_path.name
        if src_path.resolve() != dest_path.resolve():
            shutil.copy2(src_path, dest_path)
        safe_name = _sanitize_storage_key(dest_path.name)
        remote = client.upload_file("bronze", f"sus/{safe_name}", dest_path, content_type="text/csv")
        uploaded_files.append(remote)

    ig_raw_path = settings.raw_dir / "instagram_huol_raw.json"
    if not skip_instagram_api:
        ig_raw_path = run_instagram_collection(settings, max_posts=max_ig_posts)
    if ig_raw_path.exists():
        remote_ig = client.upload_file(
            "bronze",
            "instagram/instagram_huol_raw.json",
            ig_raw_path,
            content_type="application/json",
        )
        uploaded_files.append(remote_ig)

    manual_comments_path = settings.data_dir / "instagram_comments.csv"
    if manual_comments_path.exists():
        remote_comments = client.upload_file(
            "bronze",
            "instagram/instagram_comments.csv",
            manual_comments_path,
            content_type="text/csv",
        )
        uploaded_files.append(remote_comments)

    return {
        "buckets_created": created_buckets,
        "sus_files_count": len(sus_files),
        "uploaded_to_bronze": uploaded_files,
        "ig_raw_exists": ig_raw_path.exists(),
        "manual_comments_exists": manual_comments_path.exists(),
    }
