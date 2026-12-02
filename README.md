# Hospital Privado — Rumo ao Credenciamento SUS (Benchmark HUOL/UFRN)

Projeto desenvolvido para a disciplina **Sistemas de Apoio à Decisão** (Curso de Sistemas de Informação — Trabalho AV2).

## Contexto e Objetivo
Um hospital privado de Natal (RN) planeja se credenciar ao **SUS** para ofertar internações hospitalares. Para embasar a tomada de decisão estratégica, o projeto analisa o comportamento assistencial e a percepção pública de um hospital público referência na região — o **Hospital Universitário Onofre Lopes (HUOL/UFRN)** — integrando:

1. **Dados Estruturados (SUS / Dados Abertos Gov.br):** 16.046 registros de internações hospitalares do período de **Janeiro de 2024 a Dezembro de 2025**.
2. **Dados Não Estruturados (Instagram `@huol_ufrn`):** publicações oficiais coletadas via **Instagram Graph API** (`business_discovery`) e suporte a análise de comentários públicos.

---

## Arquitetura da Solução

```text
[CSVs SUS (2024-2025)] ──┐
                         ├──► [Camada BRONZE] ──► [Camada PRATA] ──► [Camada OURO + ML/NLP]
[Instagram Graph API] ───┘    Supabase Storage    Supabase Storage     Supabase Storage
                                    │                                       │
                                    └───────────────► [Data Warehouse] ◄────┘
                                                 Supabase PostgreSQL (Star Schema)
                                                            │
                                                            ▼
                                                 [Interface Streamlit]
```

### 1. Data Lake (Arquitetura Medalhão no Supabase Storage)
* **Bucket `bronze`:** arquivos brutos originais (`cp1252`) das internações SUS (`sus/*.csv`) e JSON bruto da coleta oficial do Instagram (`instagram/instagram_huol_raw.json`).
* **Bucket `silver`:** arquivos padronizados em **Parquet** (`UTF-8`), com:
  * Correção de acentuação e unificação de 50 especialidades hospitalares e municípios do RN;
  * Padronização de sexo (`FEMININO`, `MASCULINO`, `NÃO INFORMADO`) e tratamento de nulos;
  * Criação de **faixas etárias** e classificação geográfica (`Natal (Capital)`, `Região Metropolitana`, `Interior do RN / Outros`);
  * Limpeza textual (remoção de URLs, emojis, menções, hashtags, pontuação) e **tokenização** com remoção de *stopwords* em português.
* **Bucket `gold`:** resultados prontos para análise e saída dos modelos de Machine Learning e NLP (`sazonalidade_ml_gold.parquet`, `clusters_especialidades_gold.parquet`, `instagram_posts_gold.parquet`, `instagram_comments_gold.parquet`, `nlp_termos_gold.parquet`).

### 2. Data Warehouse (Star Schema no Supabase PostgreSQL)
DDL completo em [`sql/01_create_dw_schema.sql`](sql/01_create_dw_schema.sql) no schema `dw`:
* **Tabelas Fato:**
  * `dw.fato_internacoes` (grão: 1 internação hospitalar)
  * `dw.fato_comentarios` (grão: 1 comentário/registro textual analisado)
* **Dimensões:**
  * `dw.dim_tempo`
  * `dw.dim_especialidade`
  * `dw.dim_municipio`
  * `dw.dim_perfil_paciente`
  * `dw.dim_post`
  * `dw.dim_sentimento`
* **Tabelas Analíticas Ouro no DW:** `dw.gold_sazonalidade_ml`, `dw.gold_clusters_especialidades`, `dw.gold_nlp_termos`.

### 3. Machine Learning e Processamento de Linguagem Natural (NLP)
* **Sazonalidade e Previsão (`statsmodels` + `scikit-learn`):**
  * Decomposição aditiva mensal (2024–2025, período 12) em tendência, sazonalidade e resíduo;
  * Regressão `Ridge` com tendência linear e termos harmônicos cíclicos (seno/cosseno) para projeção dos próximos 6 meses.
* **Clusterização de Especialidades (`K-Means`):**
  * Segmentação das especialidades com `StandardScaler` + `KMeans` considerando volume (log), idade média, percentual de pacientes de fora de Natal, perfil feminino e coeficiente de variação mensal.
* **NLP & Análise de Sentimentos (Português):**
  * Classificação em **Positivo**, **Neutro** e **Negativo** por escore léxico adaptado ao domínio hospitalar com tratamento de **negações** (`não`, `nunca`, `sem`) e **intensificadores** (`muito`, `super`, `extremamente`);
  * Extração de **temas recorrentes** e **unigramas/bigramas** por frequência e TF-IDF médio, além de nuvem de palavras.

### Nota sobre a Instagram Graph API (`@huol_ufrn`)
Durante a execução com token oficial em `scripts/test_instagram_api.py`, foi verificado que:
* O endpoint oficial `business_discovery` retorna **HTTP 200** para perfil, legendas, datas, curtidas e contagem de comentários do `@huol_ufrn`.
* Para leitura de textos individuais de comentários de contas de terceiros (`comments{text}` ou `/{media_id}/comments`), a Meta retorna **HTTP 400 (`OAuthException #100`)** por política de privacidade/permissão da plataforma.
* Para contornar de forma transparente, o pipeline analisa todas as publicações reais da Graph API e também suporta ingestão de comentários públicos via CSV (`data/instagram_comments.csv` ou upload direto na interface Streamlit).

---

## Como Executar

### 1. Configurar ambiente
```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

Copie `.env.example` para `.env` e preencha suas credenciais:
* `IG_ACCESS_TOKEN` e `IG_USER_ID` (Meta for Developers)
* `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY` e `SUPABASE_DB_URL` (Session Pooler URI)

### 2. Testar Instagram Graph API
```powershell
python scripts/test_instagram_api.py
```

### 3. Executar Pipeline Completo (Bronze → Prata → Ouro/ML → DW)
```powershell
python scripts/run_pipeline.py
```

### 4. Iniciar Interface Streamlit
```powershell
streamlit run app/streamlit_app.py
```
