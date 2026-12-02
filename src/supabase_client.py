"""Cliente unificado para Supabase Storage (Data Lake) e PostgreSQL (Data Warehouse)."""

from __future__ import annotations

import mimetypes
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import pandas as pd
import psycopg2
import requests

from src.config import BUCKETS, Settings


class SupabaseClient:
    """Encapsula operacoes no Supabase Storage (REST) e Postgres (psycopg2/SQLAlchemy)."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings.load()
        if not self.settings.supabase_url or not self.settings.supabase_service_role_key:
            raise ValueError("SUPABASE_URL e SUPABASE_SERVICE_ROLE_KEY sao obrigatorios.")
        self.storage_base = f"{self.settings.supabase_url}/storage/v1"
        self.headers = {
            "Authorization": f"Bearer {self.settings.supabase_service_role_key}",
            "apikey": self.settings.supabase_service_role_key,
        }

    # --- Storage (Data Lake) ---

    def list_buckets(self) -> list[dict[str, Any]]:
        resp = requests.get(f"{self.storage_base}/bucket", headers=self.headers, timeout=20)
        resp.raise_for_status()
        return resp.json()

    def ensure_buckets(self, buckets: tuple[str, ...] = BUCKETS) -> list[str]:
        existing = {b["name"] for b in self.list_buckets()}
        created: list[str] = []
        for bucket in buckets:
            if bucket not in existing:
                resp = requests.post(
                    f"{self.storage_base}/bucket",
                    headers={**self.headers, "Content-Type": "application/json"},
                    json={"id": bucket, "name": bucket, "public": False},
                    timeout=20,
                )
                resp.raise_for_status()
                created.append(bucket)
        return created

    def upload_file(
        self,
        bucket: str,
        remote_path: str,
        local_path: Path,
        content_type: str | None = None,
    ) -> str:
        """Envia um arquivo local para um bucket do Supabase Storage (upsert=true)."""
        mime = content_type or mimetypes.guess_type(local_path.name)[0] or "application/octet-stream"
        url = f"{self.storage_base}/object/{bucket}/{remote_path.lstrip('/')}"
        headers = {
            **self.headers,
            "Content-Type": mime,
            "x-upsert": "true",
        }
        data = local_path.read_bytes()
        resp = requests.post(url, headers=headers, data=data, timeout=120)
        if not resp.ok:
            raise requests.HTTPError(f"{resp.status_code} {resp.reason}: {resp.text}", response=resp)
        return f"{bucket}/{remote_path.lstrip('/')}"

    def list_objects(self, bucket: str, prefix: str = "") -> list[dict[str, Any]]:
        url = f"{self.storage_base}/object/list/{bucket}"
        resp = requests.post(
            url,
            headers={**self.headers, "Content-Type": "application/json"},
            json={"prefix": prefix, "limit": 1000, "offset": 0},
            timeout=20,
        )
        resp.raise_for_status()
        return resp.json()

    # --- PostgreSQL (Data Warehouse) ---

    def get_pg_connection(self):
        dsn = self.settings.supabase_db_url
        if not dsn:
            raise ValueError("SUPABASE_DB_URL nao configurado.")
        if dsn.startswith(("postgresql://", "postgres://")):
            body = dsn.split("://", 1)[1]
            userinfo, hostinfo = body.rsplit("@", 1)
            user, raw_password = userinfo.split(":", 1)
            host_port, db_part = hostinfo.split("/", 1)
            dbname = db_part.split("?", 1)[0]
            if ":" in host_port:
                host, port_str = host_port.rsplit(":", 1)
                port = int(port_str)
            else:
                host, port = host_port, 5432
            return psycopg2.connect(
                host=host,
                port=port,
                dbname=dbname,
                user=unquote(user),
                password=unquote(raw_password),
                sslmode="require",
            )
        return psycopg2.connect(dsn)

    def execute_sql(self, sql: str) -> None:
        with self.get_pg_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql)
            conn.commit()

    def query_df(self, sql: str, params: tuple[Any, ...] | dict[str, Any] | None = None) -> pd.DataFrame:
        with self.get_pg_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                rows = cur.fetchall()
                cols = [desc[0] for desc in cur.description] if cur.description else []
            return pd.DataFrame(rows, columns=cols)
