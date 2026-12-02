"""Carga do Data Warehouse (Star Schema) no PostgreSQL do Supabase a partir das camadas Prata e Ouro."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from psycopg2.extras import execute_values

from src.config import Settings
from src.supabase_client import SupabaseClient

MESES_PT = {
    1: "Janeiro", 2: "Fevereiro", 3: "Março", 4: "Abril",
    5: "Maio", 6: "Junho", 7: "Julho", 8: "Agosto",
    9: "Setembro", 10: "Outubro", 11: "Novembro", 12: "Dezembro",
}

DIAS_SEMANA_PT = {
    0: "Segunda-feira", 1: "Terça-feira", 2: "Quarta-feira", 3: "Quinta-feira",
    4: "Sexta-feira", 5: "Sábado", 6: "Domingo",
}


def _to_sk_tempo(dt_series: pd.Series) -> pd.Series:
    return pd.to_datetime(dt_series).dt.strftime("%Y%m%d").astype(int)


def _build_dim_tempo(dates: pd.Series) -> list[tuple]:
    unique_dates = pd.Series(pd.to_datetime(dates.dropna()).dt.date.unique()).sort_values()
    rows: list[tuple] = []
    for d in unique_dates:
        ts = pd.Timestamp(d)
        mes = int(ts.month)
        dow = int(ts.dayofweek)
        rows.append(
            (
                int(ts.strftime("%Y%m%d")),
                d,
                int(ts.year),
                1 if mes <= 6 else 2,
                (mes - 1) // 3 + 1,
                mes,
                MESES_PT[mes],
                ts.strftime("%Y-%m"),
                int(ts.day),
                dow,
                DIAS_SEMANA_PT[dow],
                dow >= 5,
            )
        )
    return rows


def load_dw(
    settings: Settings | None = None,
    client: SupabaseClient | None = None,
) -> dict[str, int]:
    """Cria schema/tabelas (DDL) e popula dimensoes, fatos e tabelas Ouro no Supabase Postgres."""
    settings = settings or Settings.load()
    client = client or SupabaseClient(settings)

    ddl_path = settings.root_dir / "sql" / "01_create_dw_schema.sql"
    client.execute_sql(ddl_path.read_text(encoding="utf-8"))

    sus_df = pd.read_parquet(settings.silver_dir / "sus" / "internacoes_silver.parquet")
    posts_df = pd.read_parquet(settings.gold_dir / "instagram" / "instagram_posts_gold.parquet")
    comments_df = pd.read_parquet(settings.gold_dir / "instagram" / "instagram_comments_gold.parquet")
    saz_df = pd.read_parquet(settings.gold_dir / "sus" / "sazonalidade_ml_gold.parquet")
    clusters_df = pd.read_parquet(settings.gold_dir / "sus" / "clusters_especialidades_gold.parquet")
    nlp_terms_df = pd.read_parquet(settings.gold_dir / "instagram" / "nlp_termos_gold.parquet")

    all_dates = [pd.to_datetime(sus_df["data_internacao"])]
    if not posts_df.empty and "timestamp_post" in posts_df.columns:
        all_dates.append(pd.to_datetime(posts_df["timestamp_post"]).dt.tz_localize(None))
    if not comments_df.empty and "data_comentario" in comments_df.columns:
        all_dates.append(pd.to_datetime(comments_df["data_comentario"]).dropna())
    dim_tempo_rows = _build_dim_tempo(pd.concat(all_dates, ignore_index=True))

    with client.get_pg_connection() as conn:
        with conn.cursor() as cur:
            # Limpeza idempotente das tabelas fato/dimensoes para recarga limpa
            cur.execute(
                """
                TRUNCATE TABLE
                    dw.fato_comentarios,
                    dw.fato_internacoes,
                    dw.dim_post,
                    dw.dim_sentimento,
                    dw.dim_perfil_paciente,
                    dw.dim_municipio,
                    dw.dim_especialidade,
                    dw.dim_tempo,
                    dw.gold_sazonalidade_ml,
                    dw.gold_clusters_especialidades,
                    dw.gold_nlp_termos
                RESTART IDENTITY CASCADE;
                """
            )

            # 1. dim_tempo
            execute_values(
                cur,
                """
                INSERT INTO dw.dim_tempo (
                    sk_tempo, data_completa, ano, semestre, trimestre, mes, nome_mes,
                    mes_ano, dia, dia_semana_num, dia_semana, eh_fim_de_semana
                ) VALUES %s
                ON CONFLICT (sk_tempo) DO NOTHING;
                """,
                dim_tempo_rows,
            )

            # 2. dim_especialidade
            esp_unique = sus_df[
                ["especialidade", "grupo_especialidade", "eh_pediatrica", "eh_cirurgica"]
            ].drop_duplicates(subset=["especialidade"])
            execute_values(
                cur,
                """
                INSERT INTO dw.dim_especialidade (
                    nome_especialidade, grupo_especialidade, eh_pediatrica, eh_cirurgica
                ) VALUES %s;
                """,
                [
                    (r.especialidade, r.grupo_especialidade, bool(r.eh_pediatrica), bool(r.eh_cirurgica))
                    for r in esp_unique.itertuples(index=False)
                ],
            )
            cur.execute("SELECT nome_especialidade, sk_especialidade FROM dw.dim_especialidade;")
            esp_map = dict(cur.fetchall())

            # 3. dim_municipio
            mun_unique = sus_df[["municipio", "regiao_rn", "eh_natal"]].drop_duplicates(subset=["municipio"])
            execute_values(
                cur,
                """
                INSERT INTO dw.dim_municipio (nome_municipio, regiao_rn, eh_natal)
                VALUES %s;
                """,
                [
                    (r.municipio, r.regiao_rn, bool(r.eh_natal))
                    for r in mun_unique.itertuples(index=False)
                ],
            )
            cur.execute("SELECT nome_municipio, sk_municipio FROM dw.dim_municipio;")
            mun_map = dict(cur.fetchall())

            # 4. dim_perfil_paciente
            perf_unique = sus_df[["sexo", "faixa_etaria", "ordem_faixa"]].drop_duplicates()
            execute_values(
                cur,
                """
                INSERT INTO dw.dim_perfil_paciente (sexo, faixa_etaria, ordem_faixa)
                VALUES %s;
                """,
                [
                    (r.sexo, r.faixa_etaria, int(r.ordem_faixa))
                    for r in perf_unique.itertuples(index=False)
                ],
            )
            cur.execute("SELECT sexo, faixa_etaria, sk_perfil FROM dw.dim_perfil_paciente;")
            perf_map = {(s, f): sk for s, f, sk in cur.fetchall()}

            # 5. dim_sentimento
            execute_values(
                cur,
                "INSERT INTO dw.dim_sentimento (sentimento, polaridade_ordem) VALUES %s;",
                [("Positivo", 1), ("Neutro", 0), ("Negativo", -1)],
            )
            cur.execute("SELECT sentimento, sk_sentimento FROM dw.dim_sentimento;")
            sent_map = dict(cur.fetchall())

            # 6. dim_post
            if not posts_df.empty:
                post_rows = []
                for r in posts_df.itertuples(index=False):
                    ts = pd.to_datetime(r.timestamp_post) if pd.notna(r.timestamp_post) else None
                    sk_t = int(ts.strftime("%Y%m%d")) if ts is not None else None
                    post_rows.append(
                        (
                            str(r.id_post),
                            str(r.media_type),
                            ts.to_pydatetime() if ts is not None else None,
                            sk_t,
                            str(r.legenda_original or ""),
                            str(r.legenda_limpa or ""),
                            int(r.curtidas),
                            int(r.total_comentarios),
                            str(r.permalink or ""),
                            str(r.sentimento_legenda),
                            float(r.score_sentimento),
                            str(r.tema_principal),
                        )
                    )
                execute_values(
                    cur,
                    """
                    INSERT INTO dw.dim_post (
                        id_post, media_type, timestamp_post, sk_tempo, legenda_original,
                        legenda_limpa, curtidas, total_comentarios, permalink,
                        sentimento_legenda, score_sentimento, tema_principal
                    ) VALUES %s;
                    """,
                    post_rows,
                )
            cur.execute("SELECT id_post, sk_post FROM dw.dim_post;")
            post_map = dict(cur.fetchall())

            # 7. fato_internacoes
            sus_df["sk_tempo"] = _to_sk_tempo(sus_df["data_internacao"])
            sus_df["sk_especialidade"] = sus_df["especialidade"].map(esp_map)
            sus_df["sk_municipio"] = sus_df["municipio"].map(mun_map)
            sus_df["sk_perfil"] = [
                perf_map[(s, f)] for s, f in zip(sus_df["sexo"], sus_df["faixa_etaria"])
            ]

            fato_int_rows = [
                (
                    int(r.sk_tempo),
                    int(r.sk_especialidade),
                    int(r.sk_municipio),
                    int(r.sk_perfil),
                    pd.to_datetime(r.data_hora_internacao).to_pydatetime(),
                    int(r.hora_internacao),
                    None if pd.isna(r.idade) else int(r.idade),
                    int(r.qtd_internacoes),
                    str(r.arquivo_origem),
                )
                for r in sus_df.itertuples(index=False)
            ]
            execute_values(
                cur,
                """
                INSERT INTO dw.fato_internacoes (
                    sk_tempo, sk_especialidade, sk_municipio, sk_perfil,
                    data_hora_internacao, hora_internacao, idade, qtd_internacoes, arquivo_origem
                ) VALUES %s;
                """,
                fato_int_rows,
                page_size=2000,
            )

            # 8. fato_comentarios
            if not comments_df.empty:
                comm_rows = []
                for r in comments_df.itertuples(index=False):
                    dt_c = pd.to_datetime(r.data_comentario) if pd.notna(r.data_comentario) else None
                    sk_t = int(dt_c.strftime("%Y%m%d")) if dt_c is not None else None
                    comm_rows.append(
                        (
                            post_map.get(str(r.id_post)),
                            sk_t,
                            sent_map[str(r.sentimento)],
                            str(r.autor),
                            str(r.texto_original),
                            str(r.texto_limpo),
                            str(r.tokens),
                            int(r.curtidas),
                            float(r.score_sentimento),
                            str(r.tema_dominante),
                            str(r.fonte_registro),
                        )
                    )
                execute_values(
                    cur,
                    """
                    INSERT INTO dw.fato_comentarios (
                        sk_post, sk_tempo, sk_sentimento, autor, texto_original,
                        texto_limpo, tokens, curtidas, score_sentimento, tema_dominante, fonte_registro
                    ) VALUES %s;
                    """,
                    comm_rows,
                )

            # 9. Tabelas Ouro analiticas
            execute_values(
                cur,
                """
                INSERT INTO dw.gold_sazonalidade_ml (
                    mes_ano, data_referencia, ano, mes, internacoes_reais,
                    tendencia, sazonalidade, residuo, previsao_ml, tipo_registro
                ) VALUES %s;
                """,
                [
                    (
                        str(r.mes_ano),
                        pd.to_datetime(r.data_referencia).date(),
                        int(r.ano),
                        int(r.mes),
                        None if pd.isna(r.internacoes_reais) else int(r.internacoes_reais),
                        None if pd.isna(r.tendencia) else float(r.tendencia),
                        None if pd.isna(r.sazonalidade) else float(r.sazonalidade),
                        None if pd.isna(r.residuo) else float(r.residuo),
                        None if pd.isna(r.previsao_ml) else float(r.previsao_ml),
                        str(r.tipo_registro),
                    )
                    for r in saz_df.itertuples(index=False)
                ],
            )

            execute_values(
                cur,
                """
                INSERT INTO dw.gold_clusters_especialidades (
                    nome_especialidade, grupo_especialidade, total_internacoes,
                    idade_media, pct_interior_ou_outros, pct_feminino,
                    cv_mensal, cluster_id, perfil_cluster
                ) VALUES %s;
                """,
                [
                    (
                        str(r.nome_especialidade),
                        str(r.grupo_especialidade),
                        int(r.total_internacoes),
                        float(r.idade_media),
                        float(r.pct_interior_ou_outros),
                        float(r.pct_feminino),
                        float(r.cv_mensal),
                        int(r.cluster_id),
                        str(r.perfil_cluster),
                    )
                    for r in clusters_df.itertuples(index=False)
                ],
            )

            if not nlp_terms_df.empty:
                execute_values(
                    cur,
                    """
                    INSERT INTO dw.gold_nlp_termos (
                        termo, tipo_ngram, frequencia, tfidf_medio, fonte
                    ) VALUES %s;
                    """,
                    [
                        (str(r.termo), str(r.tipo_ngram), int(r.frequencia), float(r.tfidf_medio), str(r.fonte))
                        for r in nlp_terms_df.itertuples(index=False)
                    ],
                )

        conn.commit()

    return {
        "dim_tempo": len(dim_tempo_rows),
        "dim_especialidade": len(esp_map),
        "dim_municipio": len(mun_map),
        "dim_perfil_paciente": len(perf_map),
        "dim_post": len(post_map),
        "fato_internacoes": len(sus_df),
        "fato_comentarios": len(comments_df),
        "gold_sazonalidade_ml": len(saz_df),
        "gold_clusters_especialidades": len(clusters_df),
        "gold_nlp_termos": len(nlp_terms_df),
    }
