"""Modelos de Machine Learning (Sazonalidade e Clusterizacao) e NLP (Sentimento e Temas)."""

from __future__ import annotations

import re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.seasonal import seasonal_decompose
from unidecode import unidecode

# Lexico PT-BR adaptado para contexto geral e hospitalar/saude
POSITIVE_WORDS: dict[str, float] = {
    "parabens": 2.2, "excelente": 2.5, "otimo": 2.2, "otima": 2.2, "bom": 1.6, "boa": 1.6,
    "maravilhoso": 2.5, "maravilhosa": 2.5, "incrivel": 2.3, "perfeito": 2.4, "perfeita": 2.4,
    "gratidao": 2.4, "obrigado": 2.0, "obrigada": 2.0, "agradeco": 2.0, "humanizado": 2.1,
    "humanizacao": 2.0, "humanizar": 1.9, "acolhimento": 2.0, "empatia": 2.0, "cuidado": 1.5,
    "dedicacao": 2.0, "carinho": 2.0, "afeto": 2.0, "orgulho": 2.2, "referencia": 1.9,
    "melhor": 1.8, "sucesso": 2.0, "conquista": 2.1, "avanco": 1.8, "esperanca": 1.8,
    "cura": 2.0, "vida": 1.3, "vidas": 1.4, "saude": 1.2, "bem": 1.4, "alegria": 2.0,
    "feliz": 2.0, "competente": 2.0, "competentes": 2.0, "atencioso": 2.1, "atenciosa": 2.1,
    "eficiente": 1.9, "qualidade": 1.8, "dignidade": 1.9, "respeito": 1.8, "apoio": 1.5,
    "salvar": 1.9, "salvam": 1.9, "salvando": 1.9, "amavel": 2.0, "top": 1.8, "show": 1.8,
    "deus": 1.2, "abencoe": 1.9, "lindo": 2.0, "linda": 2.0, "amor": 2.2,
}

NEGATIVE_WORDS: dict[str, float] = {
    "ruim": -2.0, "pessimo": -2.7, "pessima": -2.7, "horrivel": -2.6, "terrivel": -2.6,
    "demora": -2.0, "demorado": -2.0, "demorada": -2.0, "espera": -1.5, "fila": -1.6,
    "descaso": -2.6, "negligencia": -2.8, "abandono": -2.5, "falta": -1.8, "faltando": -1.9,
    "lotado": -2.0, "superlotado": -2.4, "superlotacao": -2.4, "caos": -2.5, "vergonha": -2.4,
    "triste": -2.0, "tristeza": -2.0, "dor": -1.6, "sofrimento": -2.1, "problema": -1.7,
    "problemas": -1.8, "reclamacao": -2.0, "reclamar": -1.8, "insatisfeito": -2.2,
    "insatisfeita": -2.2, "grosseiro": -2.4, "mal": -1.8, "mau": -1.8, "pior": -2.4,
    "dificil": -1.3, "precario": -2.3, "precaria": -2.3, "lixo": -2.8, "absurdo": -2.4,
    "indignado": -2.4, "indignada": -2.4, "cancelado": -1.7, "cancelada": -1.7,
    "desmarcado": -1.8, "desmarcada": -1.8, "morreu": -2.2, "obito": -1.8, "erro": -2.0,
    "atraso": -1.9, "atrasado": -1.9, "sem": -0.7, "nunca": -0.8,
}

NEGATIONS = {"nao", "nem", "nunca", "jamais", "nada"}
INTENSIFIERS = {"muito": 1.4, "muita": 1.4, "super": 1.5, "extremamente": 1.6, "bastante": 1.3, "demais": 1.3}

THEME_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Atendimento e Humanização": ("atendimento", "humaniz", "acolh", "enferm", "medico", "equipe", "cuidado", "empatia", "paciente"),
    "Oncologia e Prevenção": ("cancer", "oncolog", "mama", "prevenc", "diagnostico", "sinais", "combate", "tratamento"),
    "Estrutura e Equipamentos": ("equipament", "imagem", "cirurgia", "leito", "estrutura", "obra", "reforma", "hospitalar"),
    "Ensino, Pesquisa e UFRN": ("ufrn", "residencia", "pesquisa", "universit", "ensino", "estudant", "academ", "ebserh"),
    "Acesso SUS e Serviços": ("sus", "ubs", "fila", "consulta", "exame", "vaga", "regulacao", "transplante", "gratuito"),
}


def score_ptbr_sentiment(text: str) -> tuple[str, float]:
    """Calcula polaridade (Positivo, Neutro, Negativo) e score normalizado [-1, 1]."""
    if not text or not text.strip():
        return "Neutro", 0.0

    words = [unidecode(w.lower()) for w in re.findall(r"[A-Za-zÀ-ÿ]+", text)]
    if not words:
        return "Neutro", 0.0

    total_score = 0.0
    hits = 0
    for idx, word in enumerate(words):
        val = POSITIVE_WORDS.get(word, NEGATIVE_WORDS.get(word, 0.0))
        if val == 0.0:
            continue

        window = words[max(0, idx - 2):idx]
        if any(w in NEGATIONS for w in window):
            val = -val * 0.8
        for w in window:
            if w in INTENSIFIERS:
                val *= INTENSIFIERS[w]

        total_score += val
        hits += 1

    if hits == 0:
        return "Neutro", 0.0

    norm_score = float(np.tanh(total_score / 4.0))
    if norm_score >= 0.15:
        label = "Positivo"
    elif norm_score <= -0.15:
        label = "Negativo"
    else:
        label = "Neutro"
    return label, round(norm_score, 4)


def classify_theme(text: str) -> str:
    norm = unidecode((text or "").lower())
    best_theme = "Institucional / Geral"
    best_hits = 0
    for theme, stems in THEME_KEYWORDS.items():
        hits = sum(1 for stem in stems if stem in norm)
        if hits > best_hits:
            best_hits = hits
            best_theme = theme
    return best_theme


def extract_top_terms(tokens_series: pd.Series, source_name: str, top_n: int = 30) -> pd.DataFrame:
    """Extrai unigramas e bigramas mais recorrentes com frequencia e TF-IDF medio."""
    docs = [t for t in tokens_series.fillna("").astype(str) if t.strip()]
    if not docs:
        return pd.DataFrame(columns=["termo", "tipo_ngram", "frequencia", "tfidf_medio", "fonte"])

    rows: list[dict] = []
    for ngram_range, label in [((1, 1), "unigrama"), ((2, 2), "bigrama")]:
        try:
            cv = CountVectorizer(ngram_range=ngram_range, max_features=top_n)
            counts = cv.fit_transform(docs)
            vocab = cv.get_feature_names_out()
            freq_sum = np.asarray(counts.sum(axis=0)).ravel()

            tfidf = TfidfVectorizer(ngram_range=ngram_range, vocabulary=vocab)
            tfidf_mat = tfidf.fit_transform(docs)
            tfidf_mean = np.asarray(tfidf_mat.mean(axis=0)).ravel()

            for term, freq, score in zip(vocab, freq_sum, tfidf_mean):
                rows.append(
                    {
                        "termo": term,
                        "tipo_ngram": label,
                        "frequencia": int(freq),
                        "tfidf_medio": round(float(score), 5),
                        "fonte": source_name,
                    }
                )
        except ValueError:
            continue

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["tipo_ngram", "frequencia"], ascending=[True, False]).reset_index(drop=True)
    return df


def analyze_seasonality_and_forecast(sus_df: pd.DataFrame, forecast_months: int = 6) -> tuple[pd.DataFrame, dict[str, float]]:
    """Decompoe serie mensal (2024-2025) e treina modelo Ridge sazonal para prever 2026."""
    monthly = (
        sus_df.groupby(["ano", "mes", "mes_ano"], as_index=False)["qtd_internacoes"]
        .sum()
        .sort_values(["ano", "mes"])
        .reset_index(drop=True)
    )
    monthly["data_referencia"] = pd.to_datetime(monthly["mes_ano"] + "-01").dt.date
    monthly = monthly.rename(columns={"qtd_internacoes": "internacoes_reais"})

    ts = pd.Series(monthly["internacoes_reais"].values, index=pd.to_datetime(monthly["data_referencia"]))
    if len(ts) >= 24:
        decomp = seasonal_decompose(ts, model="additive", period=12, extrapolate_trend="period")
        monthly["tendencia"] = np.round(decomp.trend.values, 2)
        monthly["sazonalidade"] = np.round(decomp.seasonal.values, 2)
        monthly["residuo"] = np.round(decomp.resid.values, 2)
    else:
        monthly["tendencia"] = np.nan
        monthly["sazonalidade"] = np.nan
        monthly["residuo"] = np.nan

    # Features ciclicas + tendencia linear para previsao ML
    monthly["t_idx"] = np.arange(len(monthly))
    for k in (1, 2):
        monthly[f"sin_{k}"] = np.sin(2 * np.pi * k * monthly["mes"] / 12.0)
        monthly[f"cos_{k}"] = np.cos(2 * np.pi * k * monthly["mes"] / 12.0)

    feature_cols = ["t_idx", "sin_1", "cos_1", "sin_2", "cos_2"]
    model = Ridge(alpha=1.0)
    model.fit(monthly[feature_cols], monthly["internacoes_reais"])
    preds_hist = model.predict(monthly[feature_cols])
    monthly["previsao_ml"] = np.round(preds_hist, 1)
    monthly["tipo_registro"] = "historico"

    metrics = {
        "mae": round(float(mean_absolute_error(monthly["internacoes_reais"], preds_hist)), 2),
        "r2": round(float(r2_score(monthly["internacoes_reais"], preds_hist)), 4),
    }

    last_date = pd.to_datetime(monthly["data_referencia"].max())
    future_rows: list[dict] = []
    for step in range(1, forecast_months + 1):
        f_date = last_date + pd.DateOffset(months=step)
        t_idx = len(monthly) - 1 + step
        mes = int(f_date.month)
        feats = pd.DataFrame(
            [
                {
                    "t_idx": t_idx,
                    "sin_1": np.sin(2 * np.pi * mes / 12.0),
                    "cos_1": np.cos(2 * np.pi * mes / 12.0),
                    "sin_2": np.sin(4 * np.pi * mes / 12.0),
                    "cos_2": np.cos(4 * np.pi * mes / 12.0),
                }
            ]
        )
        pred_val = float(model.predict(feats)[0])
        future_rows.append(
            {
                "ano": int(f_date.year),
                "mes": mes,
                "mes_ano": f_date.strftime("%Y-%m"),
                "data_referencia": f_date.date(),
                "internacoes_reais": None,
                "tendencia": None,
                "sazonalidade": None,
                "residuo": None,
                "previsao_ml": round(pred_val, 1),
                "tipo_registro": "previsao",
            }
        )

    out_cols = [
        "mes_ano",
        "data_referencia",
        "ano",
        "mes",
        "internacoes_reais",
        "tendencia",
        "sazonalidade",
        "residuo",
        "previsao_ml",
        "tipo_registro",
    ]
    result = pd.concat([monthly[out_cols], pd.DataFrame(future_rows)[out_cols]], ignore_index=True)
    return result, metrics


def cluster_specialties(sus_df: pd.DataFrame, n_clusters: int = 4) -> pd.DataFrame:
    """Agrupa especialidades via K-Means com base em volume, idade, interiorizacao e sazonalidade."""
    monthly_spec = (
        sus_df.groupby(["especialidade", "mes_ano"], as_index=False)["qtd_internacoes"]
        .sum()
    )
    cv_df = (
        monthly_spec.groupby("especialidade")["qtd_internacoes"]
        .agg(lambda s: float(s.std(ddof=0) / s.mean()) if s.mean() > 0 else 0.0)
        .reset_index(name="cv_mensal")
    )

    agg = (
        sus_df.assign(
            is_interior_outros=(~sus_df["eh_natal"]).astype(float),
            is_fem=(sus_df["sexo"] == "FEMININO").astype(float),
        )
        .groupby(["especialidade", "grupo_especialidade"], as_index=False)
        .agg(
            total_internacoes=("qtd_internacoes", "sum"),
            idade_media=("idade", "mean"),
            pct_interior_ou_outros=("is_interior_outros", "mean"),
            pct_feminino=("is_fem", "mean"),
        )
        .merge(cv_df, on="especialidade", how="left")
    )
    agg["idade_media"] = agg["idade_media"].fillna(agg["idade_media"].median()).round(1)
    agg["pct_interior_ou_outros"] = (agg["pct_interior_ou_outros"] * 100.0).round(1)
    agg["pct_feminino"] = (agg["pct_feminino"] * 100.0).round(1)
    agg["cv_mensal"] = agg["cv_mensal"].fillna(0.0).round(3)

    features = pd.DataFrame(
        {
            "log_vol": np.log1p(agg["total_internacoes"]),
            "idade_media": agg["idade_media"],
            "pct_interior": agg["pct_interior_ou_outros"],
            "pct_fem": agg["pct_feminino"],
            "cv_mensal": agg["cv_mensal"],
        }
    )
    k = min(n_clusters, len(agg))
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(features)
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    agg["cluster_id"] = km.fit_predict(x_scaled)

    # Nomeia clusters de maneira interpretavel pelos centroides
    summary = agg.groupby("cluster_id").agg(
        vol=("total_internacoes", "mean"),
        idade=("idade_media", "mean"),
        interior=("pct_interior_ou_outros", "mean"),
        cv=("cv_mensal", "mean"),
    )
    labels_map: dict[int, str] = {}
    used_names: set[str] = set()
    for cid, row in summary.sort_values("vol", ascending=False).iterrows():
        if row["idade"] < 25 and "Perfil Pediátrico / Jovem" not in used_names:
            name = "Perfil Pediátrico / Jovem"
        elif row["vol"] >= summary["vol"].quantile(0.75) and "Alta Demanda Estrutural" not in used_names:
            name = "Alta Demanda Estrutural"
        elif row["interior"] >= 60 and "Forte Demanda do Interior" not in used_names:
            name = "Forte Demanda do Interior"
        elif row["cv"] >= summary["cv"].median() and "Baixo Volume / Alta Variabilidade" not in used_names:
            name = "Baixo Volume / Alta Variabilidade"
        else:
            name = f"Demanda Intermediária (Cluster {cid})"
        used_names.add(name)
        labels_map[int(cid)] = name

    agg["perfil_cluster"] = agg["cluster_id"].map(labels_map)
    agg = agg.rename(columns={"especialidade": "nome_especialidade"})
    return agg.sort_values("total_internacoes", ascending=False).reset_index(drop=True)
