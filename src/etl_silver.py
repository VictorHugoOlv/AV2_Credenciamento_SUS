"""Camada Prata: limpeza, normalizacao de encoding, acentuacao, faixas etarias e tokenizacao NLP."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
from unidecode import unidecode

from src.config import Settings
from src.supabase_client import SupabaseClient

SPECIALTY_CANONICAL_MAP: dict[str, str] = {
    "ALERGOLOGIA PEDIATRICA": "ALERGOLOGIA PEDIÁTRICA",
    "CARDIOLOGIA": "CARDIOLOGIA",
    "CARDIOLOGIA PEDIATRICA": "CARDIOLOGIA PEDIÁTRICA",
    "CIRURGIA BARIATRICA": "CIRURGIA BARIÁTRICA",
    "CIRURGIA CARDIACA": "CIRURGIA CARDÍACA",
    "CIRURGIA CARDIOVASCULAR": "CIRURGIA CARDIOVASCULAR",
    "CIRURGIA DE CABECA E PESCOCO": "CIRURGIA DE CABEÇA E PESCOÇO",
    "CIRURGIA DO APARELHO DIGESTIVO": "CIRURGIA DO APARELHO DIGESTIVO",
    "CIRURGIA GERAL": "CIRURGIA GERAL",
    "CIRURGIA ONCOLOGICA": "CIRURGIA ONCOLÓGICA",
    "CIRURGIA PEDIATRICA GERAL": "CIRURGIA PEDIÁTRICA GERAL",
    "CIRURGIA PLASTICA": "CIRURGIA PLÁSTICA",
    "CIRURGIA TORACICA": "CIRURGIA TORÁCICA",
    "CIRURGIA VASCULAR": "CIRURGIA VASCULAR",
    "CLINICA GERAL": "CLÍNICA GERAL",
    "DERMATOLOGIA": "DERMATOLOGIA",
    "ENDOCRINOLOGIA": "ENDOCRINOLOGIA",
    "ENDOCRINOLOGIA PEDIATRICA": "ENDOCRINOLOGIA PEDIÁTRICA",
    "GASTROENTEROLOGIA": "GASTROENTEROLOGIA",
    "GASTROENTEROLOGIA PEDIATRICA": "GASTROENTEROLOGIA PEDIÁTRICA",
    "GERIATRIA": "GERIATRIA",
    "HEMATOLOGIA": "HEMATOLOGIA",
    "HEMATOLOGIA PEDIATRICA": "HEMATOLOGIA PEDIÁTRICA",
    "INFECTOLOGIA PEDIATRICA": "INFECTOLOGIA PEDIÁTRICA",
    "MASTOLOGIA": "MASTOLOGIA",
    "MEDICINA INTENSIVA": "MEDICINA INTENSIVA",
    "MEDICINA INTERVENCIONISTA": "MEDICINA INTERVENCIONISTA",
    "NEFROLOGIA": "NEFROLOGIA",
    "NEFROLOGIA PEDIATRICA": "NEFROLOGIA PEDIÁTRICA",
    "NEUROCIRURGIA": "NEUROCIRURGIA",
    "NEUROLOGIA": "NEUROLOGIA",
    "NEUROLOGIA PEDIATRICA": "NEUROLOGIA PEDIÁTRICA",
    "ODONTOLOGIA CIRURGIA BUCOMAXILO FACIAL": "ODONTOLOGIA CIRURGIA BUCOMAXILOFACIAL",
    "ODONTOLOGIA CLINICA": "ODONTOLOGIA CLÍNICA",
    "OFTALMOLOGIA": "OFTALMOLOGIA",
    "ONCO HEMATOLOGIA PEDIATRICO": "ONCO-HEMATOLOGIA PEDIÁTRICA",
    "ONCOLOGIA CLINICA": "ONCOLOGIA CLÍNICA",
    "ONCOLOGIA HEMATOLOGIA": "ONCO-HEMATOLOGIA",
    "OTORRINOLARINGOLOGIA": "OTORRINOLARINGOLOGIA",
    "PEDIATRIA": "PEDIATRIA",
    "PNEUMOLOGIA": "PNEUMOLOGIA",
    "PNEUMOLOGIA PEDIATRICA": "PNEUMOLOGIA PEDIÁTRICA",
    "POS-TRANSPLANTE": "PÓS-TRANSPLANTE",
    "PRE-TRANSPLANTE": "PRÉ-TRANSPLANTE",
    "PROCTOLOGIA": "PROCTOLOGIA",
    "PSIQUIATRIA": "PSIQUIATRIA",
    "PSIQUIATRIA PEDIATRICA": "PSIQUIATRIA PEDIÁTRICA",
    "REUMATOLOGIA": "REUMATOLOGIA",
    "REUMATOLOGIA PEDIATRICA": "REUMATOLOGIA PEDIÁTRICA",
    "UROLOGIA": "UROLOGIA",
}

GRANDE_NATAL_ASCII = {
    "PARNAMIRIM",
    "SAO GONCALO DO AMARANTE",
    "MACAIBA",
    "EXTREMOZ",
    "CEARA-MIRIM",
    "SAO JOSE DE MIPIBU",
    "NISIA FLORESTA",
    "MONTE ALEGRE",
    "VERA CRUZ",
    "MAXARANGUAPE",
    "ARES",
    "GOIANINHA",
    "BOM JESUS",
    "IELMO MARINHO",
    "TOUROS",
}

PT_STOPWORDS = {
    "a", "ao", "aos", "as", "à", "às", "com", "como", "da", "das", "de", "dela", "dele",
    "deles", "depois", "do", "dos", "e", "ela", "elas", "ele", "eles", "em", "entre",
    "era", "essa", "esse", "esta", "estao", "estar", "este", "eu", "foi", "for", "foram",
    "ha", "isso", "isto", "ja", "la", "lhe", "lhes", "mais", "mas", "me", "mesmo", "meu",
    "meus", "minha", "muito", "na", "nao", "nas", "nem", "no", "nos", "nossa", "nosso",
    "num", "numa", "o", "os", "ou", "para", "pela", "pelas", "pelo", "pelos", "por",
    "porque", "qual", "quando", "que", "quem", "sao", "se", "sem", "ser", "seu", "seus",
    "so", "sobre", "sua", "suas", "tambem", "te", "tem", "ter", "teu", "toda", "todas",
    "todo", "todos", "tu", "um", "uma", "umas", "uns", "vai", "vamos", "voce", "voces",
    "pra", "pro", "pros", "pras", "ta", "tá", "né", "ne", "ai", "aí", "aqui", "ali",
    "dia", "dias", "hoje", "cada", "ate", "até", "sobre", "entre", "ainda", "bem",
}


def _read_csv_flexible(path: Path) -> pd.DataFrame:
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return pd.read_csv(path, sep=";", encoding=enc, dtype=str)
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("utf-8", b"", 0, 1, f"Falha ao decodificar {path.name}")


def _parse_dates_series(series: pd.Series) -> pd.Series:
    cleaned = series.astype(str).str.strip()
    dt = pd.to_datetime(cleaned, format="%d/%m/%Y %H:%M", errors="coerce")
    mask = dt.isna()
    if mask.any():
        dt.loc[mask] = pd.to_datetime(cleaned.loc[mask], format="%d/%m/%Y %H:%M:%S", errors="coerce")
    mask = dt.isna()
    if mask.any():
        dt.loc[mask] = pd.to_datetime(cleaned.loc[mask], format="%d/%m/%Y", errors="coerce")
    return dt


def normalize_specialty(raw: Any) -> str:
    if pd.isna(raw) or not str(raw).strip():
        return "NÃO INFORMADA"
    key = re.sub(r"\s+", " ", unidecode(str(raw).strip().upper()))
    return SPECIALTY_CANONICAL_MAP.get(key, str(raw).strip().upper())


def classify_specialty_group(spec: str) -> str:
    s = unidecode(spec.upper())
    if "TRANSPLANTE" in s:
        return "Transplantes"
    if "ONCO" in s or "MASTOLOGIA" in s:
        return "Oncologia"
    if "CARDIO" in s:
        return "Cardiologia"
    if "NEURO" in s:
        return "Neurologia"
    if "CIRURGIA" in s or "BUCOMAXILO" in s or "UROLOGIA" in s or "PROCTOLOGIA" in s or "OTORRINO" in s or "OFTALMOLOGIA" in s:
        return "Especialidades Cirúrgicas"
    if "PEDIATR" in s:
        return "Pediatria"
    return "Clínica Médica"


def classify_age_group(age: float | int | None) -> tuple[str, int]:
    if pd.isna(age):
        return "Não Informado", 99
    a = int(age)
    if a <= 12:
        return "0-12 (Infantil)", 1
    if a <= 17:
        return "13-17 (Adolescente)", 2
    if a <= 29:
        return "18-29 (Jovem Adulto)", 3
    if a <= 44:
        return "30-44 (Adulto)", 4
    if a <= 59:
        return "45-59 (Meia-Idade)", 5
    if a <= 74:
        return "60-74 (Idoso)", 6
    return "75+ (Longevo)", 7


def normalize_sex(raw: Any) -> str:
    if pd.isna(raw) or not str(raw).strip():
        return "NÃO INFORMADO"
    val = str(raw).strip().upper()
    if val in {"F", "FEM", "FEMININO"}:
        return "FEMININO"
    if val in {"M", "MASC", "MASCULINO"}:
        return "MASCULINO"
    return "NÃO INFORMADO"


def build_municipality_normalizer(raw_series: pd.Series) -> dict[str, str]:
    """Unifica grafias de municipios preservando a forma acentuada quando existente."""
    groups: dict[str, list[str]] = {}
    for val in raw_series.dropna().astype(str):
        cleaned = re.sub(r"\s+", " ", val.strip())
        if not cleaned or unidecode(cleaned).upper() in {"NAO INFORMADO", "NAO INFORMADA"}:
            continue
        ascii_key = unidecode(cleaned).upper()
        groups.setdefault(ascii_key, []).append(cleaned.upper())

    canonical: dict[str, str] = {}
    for ascii_key, variants in groups.items():
        accented = [v for v in variants if v != ascii_key]
        chosen = accented[0] if accented else variants[0]
        canonical[ascii_key] = chosen
    return canonical


def classify_rn_region(muni_name: str) -> tuple[str, bool]:
    if muni_name == "NÃO INFORMADO":
        return "Não Informado", False
    ascii_muni = unidecode(muni_name.upper())
    if ascii_muni == "NATAL":
        return "Natal (Capital)", True
    if ascii_muni in GRANDE_NATAL_ASCII:
        return "Região Metropolitana", False
    return "Interior do RN / Outros", False


def clean_social_text(text: Any) -> tuple[str, list[str], list[str]]:
    """Limpa URLs, mencoes, hashtags e emojis; retorna (texto_limpo, tokens, hashtags)."""
    if pd.isna(text) or not str(text).strip():
        return "", [], []
    raw = str(text)
    hashtags = re.findall(r"#([A-Za-zÀ-ÿ0-9_]+)", raw)
    no_urls = re.sub(r"https?://\S+|www\.\S+", " ", raw)
    no_mentions_tags = re.sub(r"[@#]\w+", " ", no_urls)
    # Mantem apenas letras (com acento) e espacos, removendo emojis, numeros e pontuacao
    letters_only = re.sub(r"[^A-Za-zÀ-ÿ\s]", " ", no_mentions_tags)
    normalized = re.sub(r"\s+", " ", letters_only).strip().lower()

    tokens = [
        tok
        for tok in normalized.split()
        if len(tok) > 2 and unidecode(tok) not in PT_STOPWORDS and tok not in PT_STOPWORDS
    ]
    return normalized, tokens, [h.lower() for h in hashtags]


def process_sus_silver(settings: Settings) -> pd.DataFrame:
    raw_sus_dir = settings.raw_dir / "sus"
    csv_files = sorted(raw_sus_dir.glob("*.csv*"))
    if not csv_files:
        raise FileNotFoundError(f"Nenhum CSV encontrado em {raw_sus_dir}")

    frames: list[pd.DataFrame] = []
    for path in csv_files:
        df = _read_csv_flexible(path)
        df.columns = [unidecode(c.strip().lower()) for c in df.columns]
        df["arquivo_origem"] = path.name
        frames.append(df)

    raw_df = pd.concat(frames, ignore_index=True)
    raw_df["data_hora_internacao"] = _parse_dates_series(raw_df["data_internacao"])
    raw_df = raw_df.dropna(subset=["data_hora_internacao"]).copy()

    raw_df["data_internacao"] = raw_df["data_hora_internacao"].dt.date
    raw_df["hora_internacao"] = raw_df["data_hora_internacao"].dt.hour.astype(int)
    raw_df["ano"] = raw_df["data_hora_internacao"].dt.year.astype(int)
    raw_df["mes"] = raw_df["data_hora_internacao"].dt.month.astype(int)
    raw_df["mes_ano"] = raw_df["data_hora_internacao"].dt.strftime("%Y-%m")

    raw_df["especialidade"] = raw_df["especialidade"].apply(normalize_specialty)
    raw_df["grupo_especialidade"] = raw_df["especialidade"].apply(classify_specialty_group)
    raw_df["eh_pediatrica"] = raw_df["especialidade"].apply(lambda s: "PEDIATR" in unidecode(s))
    raw_df["eh_cirurgica"] = raw_df["especialidade"].apply(
        lambda s: any(k in unidecode(s) for k in ("CIRURGIA", "BUCOMAXILO", "UROLOGIA", "PROCTOLOGIA"))
    )

    muni_col = "municipio" if "municipio" in raw_df.columns else "município"
    muni_map = build_municipality_normalizer(raw_df[muni_col])

    def _norm_muni(val: Any) -> str:
        if pd.isna(val) or not str(val).strip():
            return "NÃO INFORMADO"
        key = re.sub(r"\s+", " ", unidecode(str(val).strip().upper()))
        if key in {"NAO INFORMADO", "NAO INFORMADA"}:
            return "NÃO INFORMADO"
        return muni_map.get(key, str(val).strip().upper())

    raw_df["municipio"] = raw_df[muni_col].apply(_norm_muni)
    reg_info = raw_df["municipio"].apply(classify_rn_region)
    raw_df["regiao_rn"] = [r[0] for r in reg_info]
    raw_df["eh_natal"] = [r[1] for r in reg_info]

    raw_df["idade"] = pd.to_numeric(raw_df["idade"], errors="coerce").astype("Int64")
    age_info = raw_df["idade"].apply(classify_age_group)
    raw_df["faixa_etaria"] = [a[0] for a in age_info]
    raw_df["ordem_faixa"] = [a[1] for a in age_info]

    raw_df["sexo"] = raw_df["sexo"].apply(normalize_sex)
    raw_df["qtd_internacoes"] = 1

    cols = [
        "data_hora_internacao",
        "data_internacao",
        "hora_internacao",
        "ano",
        "mes",
        "mes_ano",
        "especialidade",
        "grupo_especialidade",
        "eh_pediatrica",
        "eh_cirurgica",
        "municipio",
        "regiao_rn",
        "eh_natal",
        "idade",
        "faixa_etaria",
        "ordem_faixa",
        "sexo",
        "qtd_internacoes",
        "arquivo_origem",
    ]
    return raw_df[cols]


def process_instagram_silver(settings: Settings) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_json_path = settings.raw_dir / "instagram_huol_raw.json"
    posts_rows: list[dict[str, Any]] = []
    if raw_json_path.exists():
        payload = json.loads(raw_json_path.read_text(encoding="utf-8"))
        for post in payload.get("posts", []):
            caption = post.get("caption") or ""
            cleaned, tokens, hashtags = clean_social_text(caption)
            posts_rows.append(
                {
                    "id_post": str(post.get("id", "")),
                    "media_type": post.get("media_type", "UNKNOWN"),
                    "timestamp_post": post.get("timestamp"),
                    "legenda_original": caption,
                    "legenda_limpa": cleaned,
                    "tokens": " ".join(tokens),
                    "hashtags": " ".join(hashtags),
                    "curtidas": int(post.get("like_count") or 0),
                    "total_comentarios": int(post.get("comments_count") or 0),
                    "permalink": post.get("permalink", ""),
                }
            )
    posts_df = pd.DataFrame(posts_rows)
    if not posts_df.empty:
        posts_df["timestamp_post"] = pd.to_datetime(posts_df["timestamp_post"], utc=True, errors="coerce")

    comments_rows: list[dict[str, Any]] = []
    manual_comments_path = settings.data_dir / "instagram_comments.csv"
    if manual_comments_path.exists():
        cdf = _read_csv_flexible(manual_comments_path)
        cdf.columns = [unidecode(c.strip().lower()) for c in cdf.columns]
        for _, row in cdf.iterrows():
            texto = str(row.get("texto", "") or "").strip()
            if not texto:
                continue
            cleaned, tokens, _ = clean_social_text(texto)
            comments_rows.append(
                {
                    "id_post": str(row.get("id_post", "")).strip(),
                    "autor": str(row.get("autor", "anonimo") or "anonimo").strip(),
                    "data_comentario": row.get("data"),
                    "texto_original": texto,
                    "texto_limpo": cleaned,
                    "tokens": " ".join(tokens),
                    "curtidas": int(pd.to_numeric(row.get("curtidas"), errors="coerce") or 0),
                    "fonte_registro": "comentario_publico",
                }
            )
    comments_df = pd.DataFrame(
        comments_rows,
        columns=[
            "id_post",
            "autor",
            "data_comentario",
            "texto_original",
            "texto_limpo",
            "tokens",
            "curtidas",
            "fonte_registro",
        ],
    )
    if not comments_df.empty:
        comments_df["data_comentario"] = pd.to_datetime(comments_df["data_comentario"], errors="coerce")

    return posts_df, comments_df


def run_silver(
    settings: Settings | None = None,
    client: SupabaseClient | None = None,
) -> dict[str, object]:
    settings = settings or Settings.load()
    client = client or SupabaseClient(settings)

    silver_sus_dir = settings.silver_dir / "sus"
    silver_ig_dir = settings.silver_dir / "instagram"
    silver_sus_dir.mkdir(parents=True, exist_ok=True)
    silver_ig_dir.mkdir(parents=True, exist_ok=True)

    sus_df = process_sus_silver(settings)
    sus_parquet = silver_sus_dir / "internacoes_silver.parquet"
    sus_df.to_parquet(sus_parquet, index=False)

    posts_df, comments_df = process_instagram_silver(settings)
    posts_parquet = silver_ig_dir / "instagram_posts_silver.parquet"
    comments_parquet = silver_ig_dir / "instagram_comments_silver.parquet"
    posts_df.to_parquet(posts_parquet, index=False)
    comments_df.to_parquet(comments_parquet, index=False)

    uploaded = [
        client.upload_file("silver", "sus/internacoes_silver.parquet", sus_parquet),
        client.upload_file("silver", "instagram/instagram_posts_silver.parquet", posts_parquet),
        client.upload_file("silver", "instagram/instagram_comments_silver.parquet", comments_parquet),
    ]

    return {
        "sus_rows": len(sus_df),
        "unique_specialties": int(sus_df["especialidade"].nunique()),
        "unique_municipalities": int(sus_df["municipio"].nunique()),
        "ig_posts_rows": len(posts_df),
        "ig_comments_rows": len(comments_df),
        "uploaded_to_silver": uploaded,
    }
