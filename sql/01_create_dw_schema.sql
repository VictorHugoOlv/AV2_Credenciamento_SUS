-- Schema Dimensional (Data Warehouse) no PostgreSQL / Supabase
-- Projeto: Hospital Privado - Rumo ao Credenciamento SUS (HUOL/UFRN)

CREATE SCHEMA IF NOT EXISTS dw;

CREATE TABLE IF NOT EXISTS dw.dim_tempo (
    sk_tempo INTEGER PRIMARY KEY,
    data_completa DATE NOT NULL UNIQUE,
    ano SMALLINT NOT NULL,
    semestre SMALLINT NOT NULL,
    trimestre SMALLINT NOT NULL,
    mes SMALLINT NOT NULL,
    nome_mes VARCHAR(20) NOT NULL,
    mes_ano VARCHAR(7) NOT NULL,
    dia SMALLINT NOT NULL,
    dia_semana_num SMALLINT NOT NULL,
    dia_semana VARCHAR(20) NOT NULL,
    eh_fim_de_semana BOOLEAN NOT NULL
);

CREATE TABLE IF NOT EXISTS dw.dim_especialidade (
    sk_especialidade SERIAL PRIMARY KEY,
    nome_especialidade VARCHAR(120) NOT NULL UNIQUE,
    grupo_especialidade VARCHAR(60) NOT NULL,
    eh_pediatrica BOOLEAN NOT NULL,
    eh_cirurgica BOOLEAN NOT NULL
);

CREATE TABLE IF NOT EXISTS dw.dim_municipio (
    sk_municipio SERIAL PRIMARY KEY,
    nome_municipio VARCHAR(120) NOT NULL UNIQUE,
    regiao_rn VARCHAR(40) NOT NULL,
    eh_natal BOOLEAN NOT NULL
);

CREATE TABLE IF NOT EXISTS dw.dim_perfil_paciente (
    sk_perfil SERIAL PRIMARY KEY,
    sexo VARCHAR(20) NOT NULL,
    faixa_etaria VARCHAR(30) NOT NULL,
    ordem_faixa SMALLINT NOT NULL,
    UNIQUE (sexo, faixa_etaria)
);

CREATE TABLE IF NOT EXISTS dw.dim_sentimento (
    sk_sentimento SERIAL PRIMARY KEY,
    sentimento VARCHAR(20) NOT NULL UNIQUE,
    polaridade_ordem SMALLINT NOT NULL
);

CREATE TABLE IF NOT EXISTS dw.dim_post (
    sk_post SERIAL PRIMARY KEY,
    id_post VARCHAR(64) NOT NULL UNIQUE,
    media_type VARCHAR(40),
    timestamp_post TIMESTAMPTZ,
    sk_tempo INTEGER REFERENCES dw.dim_tempo(sk_tempo),
    legenda_original TEXT,
    legenda_limpa TEXT,
    curtidas INTEGER DEFAULT 0,
    total_comentarios INTEGER DEFAULT 0,
    permalink TEXT,
    sentimento_legenda VARCHAR(20),
    score_sentimento NUMERIC(6, 4),
    tema_principal VARCHAR(120)
);

CREATE TABLE IF NOT EXISTS dw.fato_internacoes (
    id_internacao BIGSERIAL PRIMARY KEY,
    sk_tempo INTEGER NOT NULL REFERENCES dw.dim_tempo(sk_tempo),
    sk_especialidade INTEGER NOT NULL REFERENCES dw.dim_especialidade(sk_especialidade),
    sk_municipio INTEGER NOT NULL REFERENCES dw.dim_municipio(sk_municipio),
    sk_perfil INTEGER NOT NULL REFERENCES dw.dim_perfil_paciente(sk_perfil),
    data_hora_internacao TIMESTAMP NOT NULL,
    hora_internacao SMALLINT NOT NULL,
    idade SMALLINT,
    qtd_internacoes SMALLINT NOT NULL DEFAULT 1,
    arquivo_origem VARCHAR(150) NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_fato_internacoes_tempo ON dw.fato_internacoes (sk_tempo);
CREATE INDEX IF NOT EXISTS idx_fato_internacoes_esp ON dw.fato_internacoes (sk_especialidade);
CREATE INDEX IF NOT EXISTS idx_fato_internacoes_mun ON dw.fato_internacoes (sk_municipio);
CREATE INDEX IF NOT EXISTS idx_fato_internacoes_perfil ON dw.fato_internacoes (sk_perfil);

CREATE TABLE IF NOT EXISTS dw.fato_comentarios (
    id_comentario BIGSERIAL PRIMARY KEY,
    sk_post INTEGER REFERENCES dw.dim_post(sk_post),
    sk_tempo INTEGER REFERENCES dw.dim_tempo(sk_tempo),
    sk_sentimento INTEGER NOT NULL REFERENCES dw.dim_sentimento(sk_sentimento),
    autor VARCHAR(120),
    texto_original TEXT NOT NULL,
    texto_limpo TEXT,
    tokens TEXT,
    curtidas INTEGER DEFAULT 0,
    score_sentimento NUMERIC(6, 4) NOT NULL,
    tema_dominante VARCHAR(120),
    fonte_registro VARCHAR(40) NOT NULL
);

CREATE TABLE IF NOT EXISTS dw.gold_sazonalidade_ml (
    mes_ano VARCHAR(7) PRIMARY KEY,
    data_referencia DATE NOT NULL,
    ano SMALLINT NOT NULL,
    mes SMALLINT NOT NULL,
    internacoes_reais INTEGER,
    tendencia DOUBLE PRECISION,
    sazonalidade DOUBLE PRECISION,
    residuo DOUBLE PRECISION,
    previsao_ml DOUBLE PRECISION,
    tipo_registro VARCHAR(20) NOT NULL
);

CREATE TABLE IF NOT EXISTS dw.gold_clusters_especialidades (
    nome_especialidade VARCHAR(120) PRIMARY KEY,
    grupo_especialidade VARCHAR(60) NOT NULL,
    total_internacoes INTEGER NOT NULL,
    idade_media DOUBLE PRECISION NOT NULL,
    pct_interior_ou_outros DOUBLE PRECISION NOT NULL,
    pct_feminino DOUBLE PRECISION NOT NULL,
    cv_mensal DOUBLE PRECISION NOT NULL,
    cluster_id SMALLINT NOT NULL,
    perfil_cluster VARCHAR(80) NOT NULL
);

CREATE TABLE IF NOT EXISTS dw.gold_nlp_termos (
    id_termo SERIAL PRIMARY KEY,
    termo VARCHAR(120) NOT NULL,
    tipo_ngram VARCHAR(20) NOT NULL,
    frequencia INTEGER NOT NULL,
    tfidf_medio DOUBLE PRECISION NOT NULL,
    fonte VARCHAR(40) NOT NULL
);
