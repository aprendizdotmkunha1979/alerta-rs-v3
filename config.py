"""Configuração central do pipeline V3 (fonte única de parâmetros).

V3 — versão simplificada:
    * foco do produto (desde 14/12): avisar a UBS sobre a possibilidade de CONCENTRAÇÃO
      de poluentes perto do solo = usinas de Candiota emitindo × atmosfera que não
      dispersa. O despacho é a condição; a dispersão prevista decide se a poluição fica
      perto das pessoas;
    * modelo de despacho: alerta de INÍCIO de período crítico em até 48h, com índice de
      confiança (probabilidade calibrada + faixa baixa/média/alta);
    * camada de dispersão: índice de condições desfavoráveis à dispersão PREVISTO para as
      próximas 48h, com a previsão do tempo já emitida (Open-Meteo Previous Runs);
    * um único cenário: dados do ONS com LATENCIA_H de atraso (situação real dos dados abertos);
    * sem o plano de despacho do ONS (vetado pelos mentores).

Não há variáveis de ambiente de cenário: para mudar algo, edite este arquivo.
"""

from pathlib import Path

# --- Diretórios -------------------------------------------------------------
RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
MODELS_DIR = Path("models")
ARTIFACTS_DIR = Path("artifacts")

MANIFEST_PATH = RAW_DIR / "ingestion_manifest.json"
DATASET_PATH = PROCESSED_DIR / "dataset_rs_alerta.csv"
HORAS_RECENTES_PATH = PROCESSED_DIR / "horas_recentes.csv"
CLEANING_HISTORY_PATH = PROCESSED_DIR / "cleaning_history.json"
MODELO_PATH = MODELS_DIR / "modelo_alerta.joblib"
METADADOS_PATH = MODELS_DIR / "alerta_metadata.json"

# --- Estágio 1: coleta ------------------------------------------------------
ONS_API_BASE = "https://dados.ons.org.br/api/3/action"
OPEN_METEO_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
ANOS_DESEJADOS = ("2023", "2024", "2025", "2026")
DATA_INICIO = "2023-01-01"
FUSO = "America/Sao_Paulo"

DATASETS_ONS_ENERGIA = {
    "geracao_horaria": "geracao-usina-2",
    "carga_energia": "carga-energia",
    "cmo_semi_horario": "cmo-semi-horario",
}
DATASETS_ONS_HIDRO = {
    "ear_subsistema": "ear-diario-subsistema",
    "ena_subsistema": "ena-diario-subsistema",
}
POLOS_RS = {  # clima observado coletado nos dois; o features.py usa só POLOS_CLIMA
    "candiota": {"lat": -31.5578, "lon": -53.6736},  # carvão (Candiota III e Pampa Sul)
    "canoas": {"lat": -29.9178, "lon": -51.1836},  # óleo diesel; fora do alvo desde 11/12
}

# --- Alvo: usinas a carvão de Candiota (desde 11/12/2026) ---------------------
# Diagnóstico (diagnostico_polos.py): Candiota III + Pampa Sul = 94% da geração fóssil do
# RS; a UTE Canoas (diesel) fica desligada 96% do tempo e Uruguaiana 99,5%. O alerta passa
# a ser só de Candiota. Trechos do nome da usina no ONS (comparados em maiúsculas; o ONS
# usa as duas grafias, ex.: "CANDIOTA III" e "Candiota III").
USINAS_ALVO = ("CANDIOTA", "PAMPA SUL")
POLOS_CLIMA = ("candiota",)  # clima observado usado nos atributos
VARIAVEIS_CLIMA = (
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "surface_pressure",
)

# --- Previsão do tempo já emitida (Open-Meteo Previous Runs API) -------------
# `<variavel>_previous_dayN` = valor previsto N x 24h antes da hora a que se refere.
# Arquivo das previsões: a partir de jan/2024 na maioria dos modelos; antes disso os
# atributos ficam vazios (NaN) e `previsao_sem_dado = 1`.
OPEN_METEO_PREVIOUS_RUNS = "https://previous-runs-api.open-meteo.com/v1/forecast"
INICIO_PREVISAO = "2024-01-01"
# Polos térmicos (temperatura/chuva/vento de superfície) + polos eólicos (vento forte
# tende a reduzir o despacho térmico). Coordenadas aproximadas dos parques.
POLOS_PREVISAO = {  # Canoas saiu em 11/12 (fora do alvo)
    "candiota": {**POLOS_RS["candiota"], "tipo": "termico"},
    "osorio": {"lat": -29.89, "lon": -50.27, "tipo": "eolico"},
    "santa_vitoria_do_palmar": {"lat": -33.52, "lon": -53.37, "tipo": "eolico"},
}
# wind_speed_10m (desde 14/12): vento de superfície em Candiota, usado na dispersão
# prevista. Rode o ingest_previsao.py de novo: ele baixa outra vez os blocos mensais já
# salvos que não têm alguma das colunas pedidas.
VARIAVEIS_PREVISAO = ("temperature_2m", "precipitation", "wind_speed_100m", "wind_speed_10m")
# Regra anti-vazamento: na hora t, a previsão para (t, t+24] vem da rodada de 2 dias
# antes (emitida até t-24h) e a de (t+24, t+48] da rodada de 3 dias antes (também até
# t-24h). A folga de 24h cobre o tempo de publicação de cada rodada.
OFFSETS_PREVISAO_DIAS = (2, 3)

# --- Harmonização e junção --------------------------------------------------
CODIGOS_SUBSISTEMA_SUL = {"S", "SUL"}
DEFASAGEM_SERIES_DIARIAS = 1  # dias (+1 => cada hora só vê o dia anterior fechado)
LIMITE_FFILL_HORARIO_H = 6  # ffill máximo em séries horárias (sem bfill)
LIMITE_FFILL_DIARIO_H = 72  # ffill máximo em séries diárias (Carga, EAR, ENA)
LIMITES_FFILL_POR_COLUNA_H = {"sul_cmo_r_mwh": 24}  # CMO muda devagar (ver histórico V2.3)

# Valores vazios por usina do alvo (Candiota). Regra por usina:
#   lacuna <= LIMITE_FFILL_USINA_H                -> repete o último valor da usina
#   lacuna até LACUNA_LONGA_USINA_H, usina gerando -> hora fica NaN (falha de medição)
#   lacuna até LACUNA_LONGA_USINA_H, usina parada  -> 0
#   lacuna > LACUNA_LONGA_USINA_H                  -> 0 (fora de operação; listada no histórico)
LIMITE_FFILL_USINA_H = 6
LACUNA_LONGA_USINA_H = 168
GERACAO_DESLIGADA_MW = 1.0

# Atraso dos dados abertos do ONS: na hora t, geração/CMO/carga/EAR/ENA só até t - L.
# Clima observado e previsão do tempo não atrasam.
# Medido nas fontes: 02/12/2026 11h -> geração até 30/11 23h (36h); 11/12/2026 10h ->
# até 09/12 23h (35h). Até 11/12 usávamos 48h (folga extra). Se o atraso real passar de
# LATENCIA_H, a previsão atual do app para antes da hora atual (o features.py avisa).
LATENCIA_H = 36
# Previsão mais velha que isto não é registrada na auditoria (a janela já está passando).
IDADE_MAXIMA_PREVISAO_H = 24

# --- Atributos causais ------------------------------------------------------
LAGS_H = (1, 3, 6, 24, 168)
COLUNAS_LAG = (
    "candiota_termica_mw",
    "sul_eolica_mw",
    "sul_hidraulica_mw",
    "sul_cmo_r_mwh",
    "rs_temp_media_c",
    "rs_vento_medio_kmh",
)
JANELAS_MEDIA_H = (6, 24)
COLUNAS_MEDIA = ("candiota_termica_mw", "sul_eolica_mw")

# Índice heurístico de condições desfavoráveis à dispersão (0 a 3). A MESMA regra vale
# para o índice observado (clima de agora) e para o previsto (próximas 48h).
VENTO_FRACO_KMH = 9.0
AMPLITUDE_ALTA_C = 10.0
JANELA_AMPLITUDE_H = 24
NOITE_INICIO_H = 20
NOITE_FIM_H = 8

# --- Camada de dispersão prevista (desde 14/12) -----------------------------
# Hora desfavorável = índice previsto >= INDICE_DISPERSAO_DESFAVORAVEL (de 3). Com 3, a
# hora precisa das três condições juntas: noite + vento fraco + amplitude alta (céu
# limpo), a assinatura da inversão radiativa. Com 2, qualquer noite de céu limpo contaria,
# mesmo com vento forte misturando o ar, e a camada ficaria ligada quase todo dia.
# Dispersão desfavorável nas próximas 48h = alguma das janelas (0–24h, 24–48h) com pelo
# menos HORAS_DESFAVORAVEIS_ALERTA horas desfavoráveis. Valores fixados antes de ver
# qualquer resultado, pelo conhecimento do problema. Conferir na 1ª rodada real: o
# features.py imprime a % de horas com dispersão desfavorável; se ficar acima de ~60% ou
# abaixo de ~5%, rever estes valores (sem olhar o teste) e registrar no PASSO_A_PASSO.
INDICE_DISPERSAO_DESFAVORAVEL = 3
HORAS_DESFAVORAVEIS_ALERTA = 6
PREFIXO_DISPERSAO = "disp_prev_"
# Colunas da camada de dispersão no dataset. Não são atributos do modelo de despacho: a
# dispersão não muda o despacho; ela entra só na decisão do aviso à UBS (app_logica.py).
COLUNAS_DISPERSAO_PREVISTA = tuple(
    f"{PREFIXO_DISPERSAO}{medida}_{a}a{b}h"
    for medida in ("horas", "max")
    for a, b in ((0, 24), (24, 48))
)

# --- Alvo e divisão ---------------------------------------------------------
HORIZONTE_H = 48
PERCENTIL_ALVO = 0.75
LIMIAR_MINIMO_MW = 50.0
FRACAO_TREINO = 0.8
PURGA_H = 168  # isolamento treino/teste (>= horizonte; 168 = maior lag)
COL_TEMPO = "din_instante"

# Estado "dia crítico": média da geração das usinas de Candiota nas últimas 24h acima
# do limiar (até 11/12: geração fóssil de todo o RS).
JANELA_ESTADO_H = 24
COL_ESTADO = "estado_critico_agora"  # 0 = calmo, 1 = crítico (o que a UBS sabe agora)
COL_ALVO = f"alvo_inicio_{HORIZONTE_H}h"  # calmo agora -> crítico em até 48h?
# Estado REAL em t (média de 24h sem o atraso do ONS). Só para avaliar os avisos no
# train.py: na hora t ele ainda não foi publicado, então NUNCA pode ser atributo.
COL_ESTADO_REAL = "estado_critico_real"

# Colunas do CSV que nunca entram como atributo do modelo
COLUNAS_FORA_DO_MODELO = {
    COL_TEMPO,
    "conjunto",
    COL_ESTADO,  # o modelo só vê horas calmas: o estado é constante
    COL_ESTADO_REAL,  # vazamento: é o futuro do ponto de vista dos dados do ONS
    COL_ALVO,
    "sul_termica_fossil_mw",  # contém a própria térmica do RS
    "sul_nuclear_mw",  # sempre zero no Sul
    "sul_ear_ear_max_subsistema",  # capacidade máxima: praticamente constante
    *COLUNAS_DISPERSAO_PREVISTA,  # camada de dispersão: decide o aviso, não o despacho
}

# --- Treino -----------------------------------------------------------------
SEMENTE = 42
EXPERIMENTO_MLFLOW = "rs-alerta-inicio-48h"
# Produto FIXO desde 15/12 (Passo 16). Todos os candidatos continuam sendo treinados e
# comparados, mas o produto não troca sozinho a cada rodada: isso misturaria modelos na
# auditoria. None = volta a valer o menor Brier na validação.
# Random Forest enxuto por decisão da equipe, pelo requisito de ML do desafio: ele teve o menor
# Brier na validação, mas mais avisos falsos que a proximidade (Passo 16a).
PRODUTO_FIXO = "random_forest_enxuto__completo"
# Limiar de aviso do produto: o corte da faixa alta. Na validação, deu 2,4 avisos falsos por mês
# contra 3,2 do limiar por F1. None = F1 nas previsões fora da amostra, como nos outros.
LIMIAR_AVISO_PRODUTO = 0.60
# Critério de 11/12 a 14/12 (Passo 12): o candidato de MENOR Brier na validação walk-forward,
# entre todos (regra de uma variável, logística enxuta, Random Forest, logística completa).
# Nos dados reais de 11/12, foi a regra (média de 24h calibrada).
# Candidato "logistica_enxuta": poucas variáveis fixadas aqui ANTES de rodar, pelo
# conhecimento do problema (não pelo teste).
ATRIBUTOS_ENXUTOS = (
    "candiota_termica_mw_media_24h",  # quão perto do limiar está a geração recente
    "candiota_termica_mw_media_24h_delta_24h",  # tendência: subindo ou descendo
    "horas_no_estado_atual",  # há quanto tempo está calmo
    "sul_cmo_r_mwh",  # preço da energia no Sul (aperto do sistema)
)
# ENA (chuva nos rios do Sul): o nome da coluna depende do arquivo do ONS; usa a primeira
# coluna que começa com este prefixo e contém "bruta" (ou, se não houver, a primeira do prefixo)
PREFIXO_ENA_ENXUTO = "sul_ena_"
# Candidato "random_forest_enxuto" (15/12, Passo 16): 7 variáveis + a ENA acima, fixadas
# ANTES de rodar. O Random Forest completo usa 76 e folhas de 5 horas, menos que um episódio.
ATRIBUTOS_RF_ENXUTO = (
    "candiota_termica_mw_media_24h",  # quão perto do limiar está a geração recente
    "candiota_termica_mw_media_6h",  # para onde a média de 24h está indo
    "candiota_termica_mw_media_24h_delta_24h",  # tendência do último dia
    "sul_cmo_r_mwh",  # preço da energia no Sul
    "prev_vento100_eolico_kmh_0a24h",  # vento previsto nos parques eólicos
    "prev_temp_termico_c_0a24h",  # temperatura prevista (demanda)
    "dias_uteis_proximos_2d",  # demanda de fim de semana e feriado
)
RF_ENXUTO_PARAMETROS = {"n_estimators": 500, "max_depth": 4, "min_samples_leaf": 100}
MEIA_VIDA_PESO_DIAS = 365  # janela "ponderada": peso cai à metade a cada ano
N_DOBRAS_VALIDACAO = 6  # validação walk-forward (blocos de ~3 meses)
FRACAO_INICIAL_CV = 0.5  # as dobras cobrem só a metade final do treino
AGRUPAR_AVISOS_H = 12  # alertas a menos de 12h um do outro = um aviso para a UBS

# Calibração: transforma a saída do modelo em probabilidade observada.
# "isotonica" (flexível) ou "sigmoide" (mais estável com poucos eventos). Desde 11/12 o
# train.py testa os dois e escolhe, para cada candidato, o de menor Brier na validação.
METODO_CALIBRACAO = "isotonica"  # padrão do Calibrador()
METODOS_CALIBRACAO = ("isotonica", "sigmoide")

# Intervalos de confiança no teste: reamostragem por blocos de 7 dias (as horas vizinhas
# não são independentes), 1.000 sorteios, intervalo de 90%.
BOOTSTRAP_BLOCO_DIAS = 7
BOOTSTRAP_SORTEIOS = 1000
BOOTSTRAP_NIVEL = 0.90

# Faixas do índice de confiança, sobre a probabilidade CALIBRADA (fixadas antes de ver
# o teste). A taxa de acerto de cada faixa é medida no teste e mostrada à UBS.
FAIXAS_CONFIANCA = (("baixa", 0.0), ("media", 0.30), ("alta", 0.60))
