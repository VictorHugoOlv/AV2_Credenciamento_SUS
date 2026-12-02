"""Interface interativa Streamlit — Trabalho AV2: Hospital Privado Rumo ao Credenciamento SUS."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from wordcloud import WordCloud

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import Settings
from src.etl_silver import clean_social_text
from src.ml_models import classify_theme, extract_top_terms, score_ptbr_sentiment
from src.supabase_client import SupabaseClient

st.set_page_config(
    page_title="Credenciamento SUS | Benchmark HUOL/UFRN",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

SENTIMENT_COLORS = {
    "Positivo": "#16a34a",
    "Neutro": "#64748b",
    "Negativo": "#dc2626",
}


@st.cache_data(ttl=300)
def load_data() -> dict[str, object]:
    """Carrega dados do Data Warehouse (Supabase Postgres) com fallback para Parquet local."""
    settings = Settings.load()
    source_label = "Parquet Local (Camadas Prata/Ouro)"

    # Tenta ler do Data Warehouse no Supabase Postgres
    try:
        client = SupabaseClient(settings)
        sus_df = client.query_df(
            """
            SELECT
                f.data_hora_internacao,
                t.data_completa AS data_internacao,
                f.hora_internacao,
                t.ano,
                t.mes,
                t.nome_mes,
                t.mes_ano,
                t.trimestre,
                t.dia_semana,
                e.nome_especialidade AS especialidade,
                e.grupo_especialidade,
                e.eh_pediatrica,
                e.eh_cirurgica,
                m.nome_municipio AS municipio,
                m.regiao_rn,
                m.eh_natal,
                f.idade,
                p.faixa_etaria,
                p.ordem_faixa,
                p.sexo,
                f.qtd_internacoes
            FROM dw.fato_internacoes f
            JOIN dw.dim_tempo t ON f.sk_tempo = t.sk_tempo
            JOIN dw.dim_especialidade e ON f.sk_especialidade = e.sk_especialidade
            JOIN dw.dim_municipio m ON f.sk_municipio = m.sk_municipio
            JOIN dw.dim_perfil_paciente p ON f.sk_perfil = p.sk_perfil;
            """
        )
        if not sus_df.empty:
            posts_df = client.query_df(
                """
                SELECT
                    id_post, media_type, timestamp_post, legenda_original, legenda_limpa,
                    curtidas, total_comentarios, permalink, sentimento_legenda,
                    score_sentimento, tema_principal
                FROM dw.dim_post
                ORDER BY timestamp_post DESC;
                """
            )
            comments_df = client.query_df(
                """
                SELECT
                    c.autor, t.data_completa AS data_comentario, c.texto_original,
                    c.texto_limpo, c.tokens, c.curtidas, s.sentimento,
                    c.score_sentimento, c.tema_dominante, c.fonte_registro
                FROM dw.fato_comentarios c
                JOIN dw.dim_sentimento s ON c.sk_sentimento = s.sk_sentimento
                LEFT JOIN dw.dim_tempo t ON c.sk_tempo = t.sk_tempo;
                """
            )
            saz_df = client.query_df(
                "SELECT * FROM dw.gold_sazonalidade_ml ORDER BY data_referencia;"
            )
            clusters_df = client.query_df(
                "SELECT * FROM dw.gold_clusters_especialidades ORDER BY total_internacoes DESC;"
            )
            nlp_terms_df = client.query_df("SELECT * FROM dw.gold_nlp_termos;")
            source_label = "Data Warehouse Supabase (PostgreSQL Star Schema)"
        else:
            raise ValueError("DW vazio")
    except Exception:
        sus_df = pd.read_parquet(settings.silver_dir / "sus" / "internacoes_silver.parquet")
        posts_df = pd.read_parquet(settings.gold_dir / "instagram" / "instagram_posts_gold.parquet")
        comments_df = pd.read_parquet(settings.gold_dir / "instagram" / "instagram_comments_gold.parquet")
        saz_df = pd.read_parquet(settings.gold_dir / "sus" / "sazonalidade_ml_gold.parquet")
        clusters_df = pd.read_parquet(settings.gold_dir / "sus" / "clusters_especialidades_gold.parquet")
        nlp_terms_df = pd.read_parquet(settings.gold_dir / "instagram" / "nlp_termos_gold.parquet")

    metrics_path = settings.gold_dir / "sus" / "ml_metrics.json"
    ml_metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}

    return {
        "source": source_label,
        "sus": sus_df,
        "posts": posts_df,
        "comments": comments_df,
        "sazonalidade": saz_df,
        "clusters": clusters_df,
        "nlp_terms": nlp_terms_df,
        "ml_metrics": ml_metrics,
    }


def render_wordcloud(tokens_series: pd.Series, title: str) -> None:
    text = " ".join(tokens_series.fillna("").astype(str).tolist()).strip()
    if not text:
        st.info("Sem tokens suficientes para gerar nuvem de palavras.")
        return
    wc = WordCloud(
        width=900,
        height=420,
        background_color="white",
        colormap="viridis",
        max_words=90,
        collocations=False,
    ).generate(text)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title(title, fontsize=12)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def main() -> None:
    data = load_data()
    sus_df: pd.DataFrame = data["sus"].copy()
    posts_df: pd.DataFrame = data["posts"].copy()
    comments_df: pd.DataFrame = data["comments"].copy()
    saz_df: pd.DataFrame = data["sazonalidade"].copy()
    clusters_df: pd.DataFrame = data["clusters"].copy()
    nlp_terms_df: pd.DataFrame = data["nlp_terms"].copy()
    ml_metrics: dict = data["ml_metrics"]

    st.title("🏥 Hospital Privado — Rumo ao Credenciamento SUS")
    st.caption(
        "Benchmarking estratégico com dados do **HUOL/UFRN** (Internações SUS 2024–2025 + Instagram `@huol_ufrn`) "
        f"| Fonte ativa: **{data['source']}**"
    )

    # Sidebar — Filtros globais
    st.sidebar.header("Filtros Analíticos (SUS)")
    anos = sorted(sus_df["ano"].dropna().unique().tolist())
    sel_anos = st.sidebar.multiselect("Ano da Internação", options=anos, default=anos)

    regioes = sorted(sus_df["regiao_rn"].dropna().unique().tolist())
    sel_regioes = st.sidebar.multiselect("Região de Residência", options=regioes, default=regioes)

    grupos = sorted(sus_df["grupo_especialidade"].dropna().unique().tolist())
    sel_grupos = st.sidebar.multiselect("Grupo de Especialidade", options=grupos, default=grupos)

    sexos = sorted(sus_df["sexo"].dropna().unique().tolist())
    sel_sexos = st.sidebar.multiselect("Sexo do Paciente", options=sexos, default=sexos)

    filtered = sus_df[
        sus_df["ano"].isin(sel_anos)
        & sus_df["regiao_rn"].isin(sel_regioes)
        & sus_df["grupo_especialidade"].isin(sel_grupos)
        & sus_df["sexo"].isin(sel_sexos)
    ].copy()

    st.sidebar.markdown("---")
    st.sidebar.caption(f"Registros filtrados: **{len(filtered):,}** / {len(sus_df):,}".replace(",", "."))

    tabs = st.tabs(
        [
            "📊 Visão Executiva",
            "🩺 Especialidades & Perfil (P1 e P2)",
            "🗺️ Municípios RN (P3)",
            "📈 Sazonalidade & ML (P4)",
            "💬 Instagram, Temas & Sentimentos (P5 e P6)",
        ]
    )

    # --- ABA 1: VISAO EXECUTIVA ---
    with tabs[0]:
        total_int = int(filtered["qtd_internacoes"].sum())
        n_espec = int(filtered["especialidade"].nunique())
        n_muni = int(filtered["municipio"].nunique())
        idade_media = float(filtered["idade"].dropna().mean()) if not filtered["idade"].dropna().empty else 0.0
        pct_fora_natal = (
            float((~filtered["eh_natal"]).mean() * 100.0) if not filtered.empty else 0.0
        )

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Total de Internações", f"{total_int:,}".replace(",", "."))
        c2.metric("Especialidades", f"{n_espec}")
        c3.metric("Municípios Atendidos", f"{n_muni}")
        c4.metric("Idade Média (anos)", f"{idade_media:.1f}")
        c5.metric("Fora de Natal (%)", f"{pct_fora_natal:.1f}%")

        st.subheader("Arquitetura da Solução (Data Lake + Data Warehouse + ML/NLP)")
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.info(
                "**1. Data Lake (Supabase Storage)**\n\n"
                "- **Bronze:** 8 CSVs brutos do SUS (2024–2025) + JSON oficial `@huol_ufrn`\n"
                "- **Prata:** Normalização UTF-8, correção de acentuação, faixas etárias, limpeza e tokenização NLP\n"
                "- **Ouro:** Séries temporais ML, clusters e métricas de sentimento/TF-IDF"
            )
        with col_b:
            st.success(
                "**2. Data Warehouse (PostgreSQL Star Schema)**\n\n"
                "- **Fatos:** `dw.fato_internacoes` e `dw.fato_comentarios`\n"
                "- **Dimensões:** `dim_tempo`, `dim_especialidade`, `dim_municipio`, `dim_perfil_paciente`, `dim_post`, `dim_sentimento`"
            )
        with col_c:
            st.warning(
                "**3. Machine Learning & NLP**\n\n"
                "- **Séries Temporais:** Decomposição sazonal + Regressão Ridge cíclica\n"
                "- **Clusterização:** K-Means por perfil de especialidade\n"
                "- **NLP PT-BR:** Análise de sentimento (Positivo/Neutro/Negativo) + N-gramas TF-IDF"
            )

        st.subheader("Síntese das 6 Perguntas de Negócio")
        if not filtered.empty:
            top_esp = filtered["especialidade"].value_counts().index[0]
            top_esp_qtd = int(filtered["especialidade"].value_counts().iloc[0])
            top_faixa = filtered["faixa_etaria"].value_counts().index[0]
            st.markdown(
                f"""
                1. **Especialidades líderes:** `{top_esp}` lidera o recorte atual com **{top_esp_qtd:,}** internações.
                2. **Perfil predominante:** faixa etária mais frequente é **{top_faixa}** e idade média de **{idade_media:.1f} anos**.
                3. **Origem geográfica:** **{pct_fora_natal:.1f}%** das internações atendem residentes de fora da capital Natal.
                4. **Sazonalidade:** analisada mês a mês (2024 vs 2025) com decomposição aditiva e projeção de 6 meses na aba *Sazonalidade & ML*.
                5. **Temas no Instagram:** extraídos via TF-IDF/N-gramas sobre as legendas oficiais e comentários.
                6. **Sentimentos:** classificados em **Positivo**, **Neutro** e **Negativo** na aba *Instagram, Temas & Sentimentos*.
                """.replace(",", ".")
            )

    # --- ABA 2: ESPECIALIDADES & PERFIL ---
    with tabs[1]:
        if filtered.empty:
            st.warning("Nenhum dado disponível para os filtros selecionados.")
        else:
            st.subheader("Pergunta 1 — Especialidades que concentram o maior número de internações")
            top_n = st.slider("Quantidade de especialidades no ranking", 5, 30, 15)
            esp_counts = (
                filtered.groupby(["especialidade", "grupo_especialidade"], as_index=False)["qtd_internacoes"]
                .sum()
                .sort_values("qtd_internacoes", ascending=False)
            )
            col1, col2 = st.columns([2, 1])
            with col1:
                fig_esp = px.bar(
                    esp_counts.head(top_n).sort_values("qtd_internacoes"),
                    x="qtd_internacoes",
                    y="especialidade",
                    color="grupo_especialidade",
                    orientation="h",
                    title=f"Top {top_n} Especialidades por Volume de Internações",
                    labels={"qtd_internacoes": "Internações", "especialidade": "Especialidade", "grupo_especialidade": "Grupo"},
                )
                fig_esp.update_layout(height=540, yaxis_title="")
                st.plotly_chart(fig_esp, use_container_width=True)
            with col2:
                grp_counts = (
                    filtered.groupby("grupo_especialidade", as_index=False)["qtd_internacoes"]
                    .sum()
                    .sort_values("qtd_internacoes", ascending=False)
                )
                fig_grp = px.pie(
                    grp_counts,
                    values="qtd_internacoes",
                    names="grupo_especialidade",
                    hole=0.45,
                    title="Participação por Grupo Clínico",
                )
                fig_grp.update_layout(height=540)
                st.plotly_chart(fig_grp, use_container_width=True)

            st.subheader("Pergunta 2 — Perfil etário e de gênero dos pacientes internados")
            perf_df = (
                filtered.groupby(["ordem_faixa", "faixa_etaria", "sexo"], as_index=False)["qtd_internacoes"]
                .sum()
                .sort_values("ordem_faixa")
            )
            c_left, c_right = st.columns([2, 1])
            with c_left:
                fig_perf = px.bar(
                    perf_df,
                    x="faixa_etaria",
                    y="qtd_internacoes",
                    color="sexo",
                    barmode="group",
                    title="Distribuição por Faixa Etária e Sexo",
                    labels={"faixa_etaria": "Faixa Etária", "qtd_internacoes": "Internações", "sexo": "Sexo"},
                )
                st.plotly_chart(fig_perf, use_container_width=True)
            with c_right:
                fig_box = px.box(
                    filtered.dropna(subset=["idade"]),
                    x="sexo",
                    y="idade",
                    color="sexo",
                    title="Distribuição de Idade por Sexo",
                    labels={"sexo": "Sexo", "idade": "Idade (anos)"},
                )
                st.plotly_chart(fig_box, use_container_width=True)

    # --- ABA 3: MUNICIPIOS ---
    with tabs[2]:
        if filtered.empty:
            st.warning("Nenhum dado disponível para os filtros selecionados.")
        else:
            st.subheader("Pergunta 3 — Padrões por município (Natal vs Interior)")
            reg_df = (
                filtered.groupby("regiao_rn", as_index=False)["qtd_internacoes"]
                .sum()
                .sort_values("qtd_internacoes", ascending=False)
            )
            c_m1, c_m2 = st.columns([1, 2])
            with c_m1:
                fig_reg = px.pie(
                    reg_df,
                    values="qtd_internacoes",
                    names="regiao_rn",
                    hole=0.4,
                    title="Proporção Capital vs Região Metropolitana vs Interior",
                )
                st.plotly_chart(fig_reg, use_container_width=True)
            with c_m2:
                incluir_natal = st.checkbox("Incluir NATAL no ranking de municípios", value=True)
                mun_base = filtered if incluir_natal else filtered[~filtered["eh_natal"]]
                top_muni = (
                    mun_base.groupby(["municipio", "regiao_rn"], as_index=False)["qtd_internacoes"]
                    .sum()
                    .sort_values("qtd_internacoes", ascending=False)
                    .head(20)
                )
                fig_muni = px.bar(
                    top_muni.sort_values("qtd_internacoes"),
                    x="qtd_internacoes",
                    y="municipio",
                    color="regiao_rn",
                    orientation="h",
                    title="Top 20 Municípios de Residência",
                    labels={"qtd_internacoes": "Internações", "municipio": "Município", "regiao_rn": "Região"},
                )
                fig_muni.update_layout(height=520, yaxis_title="")
                st.plotly_chart(fig_muni, use_container_width=True)

            st.subheader("Especialidades mais demandadas por Região de Origem")
            top10_specs = filtered["especialidade"].value_counts().head(10).index.tolist()
            heat_df = (
                filtered[filtered["especialidade"].isin(top10_specs)]
                .groupby(["especialidade", "regiao_rn"], as_index=False)["qtd_internacoes"]
                .sum()
                .pivot(index="especialidade", columns="regiao_rn", values="qtd_internacoes")
                .fillna(0)
            )
            fig_heat = px.imshow(
                heat_df,
                text_auto=True,
                aspect="auto",
                color_continuous_scale="Blues",
                title="Mapa de Calor: Top 10 Especialidades × Região de Origem",
            )
            st.plotly_chart(fig_heat, use_container_width=True)

    # --- ABA 4: SAZONALIDADE & ML ---
    with tabs[3]:
        st.subheader("Pergunta 4 — Sazonalidade nas internações (2024 vs 2025) & Machine Learning")
        comp_df = (
            filtered.groupby(["ano", "mes"], as_index=False)["qtd_internacoes"]
            .sum()
            .sort_values(["ano", "mes"])
        )
        fig_comp = px.line(
            comp_df,
            x="mes",
            y="qtd_internacoes",
            color="ano",
            markers=True,
            title="Comparativo Mensal de Internações (2024 vs 2025 — filtros aplicados)",
            labels={"mes": "Mês", "qtd_internacoes": "Internações", "ano": "Ano"},
        )
        fig_comp.update_xaxes(dtick=1)
        st.plotly_chart(fig_comp, use_container_width=True)

        st.markdown("### Modelo 1 — Decomposição Sazonal & Previsão de Demanda (Ridge Cíclico)")
        if ml_metrics:
            m1, m2 = st.columns(2)
            m1.metric("MAE do Modelo (internações/mês)", f"{ml_metrics.get('mae', '-')}")
            m2.metric("R² (Ajuste Sazonal 2024–2025)", f"{ml_metrics.get('r2', '-')}")

        hist_saz = saz_df[saz_df["tipo_registro"] == "historico"]
        prev_saz = saz_df[saz_df["tipo_registro"] == "previsao"]
        fig_ml = go.Figure()
        fig_ml.add_trace(
            go.Scatter(
                x=hist_saz["mes_ano"],
                y=hist_saz["internacoes_reais"],
                mode="lines+markers",
                name="Internações Reais",
                line=dict(color="#1d4ed8", width=3),
            )
        )
        fig_ml.add_trace(
            go.Scatter(
                x=saz_df["mes_ano"],
                y=saz_df["previsao_ml"],
                mode="lines+markers",
                name="Modelo ML (Ajuste + Previsão 2026)",
                line=dict(color="#f97316", dash="dash", width=2.5),
            )
        )
        if not hist_saz["tendencia"].isna().all():
            fig_ml.add_trace(
                go.Scatter(
                    x=hist_saz["mes_ano"],
                    y=hist_saz["tendencia"],
                    mode="lines",
                    name="Tendência (Decomposição)",
                    line=dict(color="#10b981", width=2),
                )
            )
        fig_ml.update_layout(title="Série Histórica, Tendência e Projeção ML (6 meses)", xaxis_title="Mês/Ano", yaxis_title="Internações")
        st.plotly_chart(fig_ml, use_container_width=True)

        if not hist_saz["sazonalidade"].isna().all():
            fig_seas = px.bar(
                hist_saz.head(12),
                x="mes",
                y="sazonalidade",
                title="Efeito Sazonal Médio por Mês do Ano (Desvio em relação à tendência)",
                labels={"mes": "Mês", "sazonalidade": "Efeito Sazonal (internações)"},
            )
            fig_seas.update_xaxes(dtick=1)
            st.plotly_chart(fig_seas, use_container_width=True)

        st.markdown("### Modelo 2 — Clusterização K-Means das Especialidades")
        fig_cl = px.scatter(
            clusters_df,
            x="pct_interior_ou_outros",
            y="total_internacoes",
            size="idade_media",
            color="perfil_cluster",
            hover_name="nome_especialidade",
            hover_data=["idade_media", "pct_feminino", "cv_mensal"],
            title="Segmentação Estratégica de Especialidades (Volume × % Fora de Natal)",
            labels={
                "pct_interior_ou_outros": "% Pacientes Fora de Natal",
                "total_internacoes": "Total de Internações (2024–2025)",
                "perfil_cluster": "Cluster",
            },
        )
        st.plotly_chart(fig_cl, use_container_width=True)
        st.dataframe(clusters_df, use_container_width=True, hide_index=True)

    # --- ABA 5: INSTAGRAM, TEMAS & SENTIMENTOS ---
    with tabs[4]:
        st.subheader("Perguntas 5 e 6 — Percepções, Temas Recorrentes e Sentimentos (`@huol_ufrn`)")
        st.info(
            "**Nota sobre a coleta na Instagram Graph API:** O endpoint oficial `business_discovery` coleta "
            "as publicações públicas, legendas e contadores do `@huol_ufrn` (`HTTP 200`). Para textos individuais "
            "de comentários de contas de terceiros, a Meta retorna bloqueio oficial `(#100)`. "
            "Por isso, exibimos abaixo os posts reais coletados pela API e suportamos carga/upload de comentários públicos em CSV."
        )

        # Carregamento interativo opcional de comentarios CSV
        with st.expander("📥 Carregar ou testar CSV de comentários públicos do Instagram"):
            uploaded_csv = st.file_uploader(
                "Envie um CSV com colunas: id_post;autor;data;texto;curtidas",
                type=["csv"],
            )
            if uploaded_csv is not None:
                up_df = pd.read_csv(uploaded_csv, sep=";", dtype=str)
                up_rows = []
                for _, r in up_df.iterrows():
                    txt = str(r.get("texto", "") or "").strip()
                    if not txt:
                        continue
                    cleaned, tokens, _ = clean_social_text(txt)
                    sent, sc = score_ptbr_sentiment(txt)
                    up_rows.append(
                        {
                            "autor": r.get("autor", "anonimo"),
                            "data_comentario": r.get("data", ""),
                            "texto_original": txt,
                            "texto_limpo": cleaned,
                            "tokens": " ".join(tokens),
                            "curtidas": int(pd.to_numeric(r.get("curtidas"), errors="coerce") or 0),
                            "sentimento": sent,
                            "score_sentimento": sc,
                            "tema_dominante": classify_theme(txt),
                            "fonte_registro": "upload_sessao",
                        }
                    )
                if up_rows:
                    comments_df = pd.DataFrame(up_rows)
                    st.success(f"{len(comments_df)} comentários processados em tempo real!")

        # Analise dos comentarios (se houver) ou das legendas oficiais
        has_comments = not comments_df.empty
        view_mode = st.radio(
            "Base textual em análise:",
            options=["Comentários Públicos", "Publicações Oficiais (@huol_ufrn via Graph API)"]
            if has_comments
            else ["Publicações Oficiais (@huol_ufrn via Graph API)"],
            horizontal=True,
        )

        if view_mode == "Comentários Públicos" and has_comments:
            target_df = comments_df.copy()
            sent_col = "sentimento"
            theme_col = "tema_dominante"
            text_col = "texto_original"
            tokens_series = target_df["tokens"]
            terms_sub = extract_top_terms(tokens_series, "comentarios_sessao", top_n=25)
        else:
            target_df = posts_df.copy()
            sent_col = "sentimento_legenda"
            theme_col = "tema_principal"
            text_col = "legenda_original"
            if "tokens" not in target_df.columns:
                target_df["tokens"] = target_df["legenda_limpa"].fillna("")
            tokens_series = target_df["tokens"]
            terms_sub = (
                nlp_terms_df[nlp_terms_df["fonte"] == "legendas_posts"]
                if not nlp_terms_df.empty
                else extract_top_terms(tokens_series, "legendas_posts", top_n=25)
            )

        if target_df.empty:
            st.warning("Nenhum registro textual carregado.")
        else:
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Registros Analisados", len(target_df))
            k2.metric("Positivos", int((target_df[sent_col] == "Positivo").sum()))
            k3.metric("Neutros", int((target_df[sent_col] == "Neutro").sum()))
            k4.metric("Negativos", int((target_df[sent_col] == "Negativo").sum()))

            col_s1, col_s2 = st.columns(2)
            with col_s1:
                sent_counts = target_df[sent_col].value_counts().reset_index()
                sent_counts.columns = ["sentimento", "qtd"]
                fig_sent = px.pie(
                    sent_counts,
                    values="qtd",
                    names="sentimento",
                    color="sentimento",
                    color_discrete_map=SENTIMENT_COLORS,
                    hole=0.45,
                    title="Distribuição de Sentimentos",
                )
                st.plotly_chart(fig_sent, use_container_width=True)
            with col_s2:
                theme_counts = target_df[theme_col].value_counts().reset_index()
                theme_counts.columns = ["tema", "qtd"]
                fig_theme = px.bar(
                    theme_counts.sort_values("qtd"),
                    x="qtd",
                    y="tema",
                    orientation="h",
                    title="Temas Mais Recorrentes",
                    labels={"qtd": "Publicações / Comentários", "tema": "Tema"},
                )
                st.plotly_chart(fig_theme, use_container_width=True)

            col_w1, col_w2 = st.columns(2)
            with col_w1:
                render_wordcloud(tokens_series, "Nuvem de Palavras (Texto Limpo e Tokenizado)")
            with col_w2:
                if not terms_sub.empty:
                    uni = terms_sub[terms_sub["tipo_ngram"] == "unigrama"].head(15)
                    fig_uni = px.bar(
                        uni.sort_values("frequencia"),
                        x="frequencia",
                        y="termo",
                        orientation="h",
                        color="tfidf_medio",
                        title="Top 15 Palavras Mais Recorrentes (Frequência & TF-IDF)",
                        labels={"frequencia": "Frequência", "termo": "Palavra", "tfidf_medio": "TF-IDF Médio"},
                    )
                    st.plotly_chart(fig_uni, use_container_width=True)

            if not terms_sub.empty:
                bi = terms_sub[terms_sub["tipo_ngram"] == "bigrama"].head(15)
                if not bi.empty:
                    fig_bi = px.bar(
                        bi.sort_values("frequencia"),
                        x="frequencia",
                        y="termo",
                        orientation="h",
                        title="Top 15 Expressões / Bigramas Mais Recorrentes",
                        labels={"frequencia": "Frequência", "termo": "Bigrama"},
                    )
                    st.plotly_chart(fig_bi, use_container_width=True)

            st.subheader("Amostra de Registros Classificados")
            cols_show = [c for c in ["timestamp_post", "data_comentario", "autor", sent_col, "score_sentimento", theme_col, "curtidas", "total_comentarios", text_col] if c in target_df.columns]
            st.dataframe(target_df[cols_show].head(30), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
