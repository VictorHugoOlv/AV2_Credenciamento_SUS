"""Camada Ouro: agregacoes analiticas, modelos ML (sazonalidade/clusters) e NLP (sentimento/temas)."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from src.config import Settings
from src.ml_models import (
    analyze_seasonality_and_forecast,
    classify_theme,
    cluster_specialties,
    extract_top_terms,
    score_ptbr_sentiment,
)
from src.supabase_client import SupabaseClient


def run_gold(
    settings: Settings | None = None,
    client: SupabaseClient | None = None,
) -> dict[str, Any]:
    """Le Parquet da camada Prata, gera tabelas Ouro e sobe para o bucket 'gold'."""
    settings = settings or Settings.load()
    client = client or SupabaseClient(settings)

    gold_sus_dir = settings.gold_dir / "sus"
    gold_ig_dir = settings.gold_dir / "instagram"
    gold_sus_dir.mkdir(parents=True, exist_ok=True)
    gold_ig_dir.mkdir(parents=True, exist_ok=True)

    sus_silver_path = settings.silver_dir / "sus" / "internacoes_silver.parquet"
    posts_silver_path = settings.silver_dir / "instagram" / "instagram_posts_silver.parquet"
    comments_silver_path = settings.silver_dir / "instagram" / "instagram_comments_silver.parquet"

    sus_df = pd.read_parquet(sus_silver_path)
    posts_df = pd.read_parquet(posts_silver_path)
    comments_df = pd.read_parquet(comments_silver_path)

    # 1. Ouro SUS: Sazonalidade + Previsao ML
    sazonalidade_df, ml_metrics = analyze_seasonality_and_forecast(sus_df, forecast_months=6)
    saz_path = gold_sus_dir / "sazonalidade_ml_gold.parquet"
    sazonalidade_df.to_parquet(saz_path, index=False)

    # 2. Ouro SUS: Clusterizacao de Especialidades
    clusters_df = cluster_specialties(sus_df, n_clusters=4)
    clusters_path = gold_sus_dir / "clusters_especialidades_gold.parquet"
    clusters_df.to_parquet(clusters_path, index=False)

    # 3. Ouro SUS: Cubos agregados para consumo rapido
    resumo_esp_df = (
        sus_df.groupby(["especialidade", "grupo_especialidade", "regiao_rn", "ano"], as_index=False)
        .agg(total_internacoes=("qtd_internacoes", "sum"), idade_media=("idade", "mean"))
    )
    resumo_esp_path = gold_sus_dir / "resumo_especialidade_regiao.parquet"
    resumo_esp_df.to_parquet(resumo_esp_path, index=False)

    # 4. Ouro Instagram: Sentimento e Temas nas legendas dos posts
    if not posts_df.empty:
        sent_posts = posts_df["legenda_original"].fillna("").apply(score_ptbr_sentiment)
        posts_df["sentimento_legenda"] = [s[0] for s in sent_posts]
        posts_df["score_sentimento"] = [s[1] for s in sent_posts]
        posts_df["tema_principal"] = posts_df["legenda_original"].fillna("").apply(classify_theme)
    else:
        posts_df["sentimento_legenda"] = pd.Series(dtype="object")
        posts_df["score_sentimento"] = pd.Series(dtype="float64")
        posts_df["tema_principal"] = pd.Series(dtype="object")

    posts_gold_path = gold_ig_dir / "instagram_posts_gold.parquet"
    posts_df.to_parquet(posts_gold_path, index=False)

    # 5. Ouro Instagram: Sentimento e Temas nos comentarios (quando presentes)
    if not comments_df.empty:
        sent_comm = comments_df["texto_original"].fillna("").apply(score_ptbr_sentiment)
        comments_df["sentimento"] = [s[0] for s in sent_comm]
        comments_df["score_sentimento"] = [s[1] for s in sent_comm]
        comments_df["tema_dominante"] = comments_df["texto_original"].fillna("").apply(classify_theme)
    else:
        comments_df["sentimento"] = pd.Series(dtype="object")
        comments_df["score_sentimento"] = pd.Series(dtype="float64")
        comments_df["tema_dominante"] = pd.Series(dtype="object")

    comments_gold_path = gold_ig_dir / "instagram_comments_gold.parquet"
    comments_df.to_parquet(comments_gold_path, index=False)

    # 6. Ouro NLP: Termos e Bigramas mais recorrentes
    terms_frames = [extract_top_terms(posts_df.get("tokens", pd.Series(dtype=str)), "legendas_posts", top_n=40)]
    if not comments_df.empty:
        terms_frames.append(extract_top_terms(comments_df["tokens"], "comentarios_publicos", top_n=40))
    nlp_terms_df = pd.concat(terms_frames, ignore_index=True)
    nlp_terms_path = gold_ig_dir / "nlp_termos_gold.parquet"
    nlp_terms_df.to_parquet(nlp_terms_path, index=False)

    metrics_path = gold_sus_dir / "ml_metrics.json"
    metrics_path.write_text(json.dumps(ml_metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    uploaded = [
        client.upload_file("gold", "sus/sazonalidade_ml_gold.parquet", saz_path),
        client.upload_file("gold", "sus/clusters_especialidades_gold.parquet", clusters_path),
        client.upload_file("gold", "sus/resumo_especialidade_regiao.parquet", resumo_esp_path),
        client.upload_file("gold", "sus/ml_metrics.json", metrics_path, content_type="application/json"),
        client.upload_file("gold", "instagram/instagram_posts_gold.parquet", posts_gold_path),
        client.upload_file("gold", "instagram/instagram_comments_gold.parquet", comments_gold_path),
        client.upload_file("gold", "instagram/nlp_termos_gold.parquet", nlp_terms_path),
    ]

    return {
        "ml_seasonality_metrics": ml_metrics,
        "clusters_count": int(clusters_df["cluster_id"].nunique()),
        "posts_gold_rows": len(posts_df),
        "comments_gold_rows": len(comments_df),
        "nlp_terms_rows": len(nlp_terms_df),
        "uploaded_to_gold": uploaded,
    }
