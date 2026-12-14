# V3 — Risco de concentração de poluentes em 48h (despacho × dispersão)

Estado em 14/12/2026. Desde o Passo 13 o foco do produto é a **possibilidade de concentração de
poluentes perto do solo**. Os resultados reais e as mitigações estão no Passo 9, e desde o
Passo 10 o alerta é só das usinas a carvão de Candiota. A V3 substitui a V2.4 porque o plano
de despacho do ONS foi vetado pelos mentores e o projeto tinha mais cenários e scripts do que
o produto precisa.

## O produto

**Pergunta da UBS:** "Nas próximas 48h, há risco de a poluição de Candiota se concentrar perto
do solo?"

**Resposta do sistema:** duas camadas combinadas.

1. **Despacho (modelo):** as usinas de Candiota estão em período crítico, ou ele vai começar em
   até 48h? Vem com:
   - probabilidade **calibrada** de início, dada pelo candidato de menor Brier na validação.
     Desde o Passo 12 é a média de 24h calibrada, um modelo de uma variável; antes era o
     Random Forest;
   - **faixa de confiança**: baixa (< 30%), média (30–60%) ou alta (≥ 60%);
   - **taxa de acerto histórica da faixa** no teste. Exemplo de texto: "nos testes, quando o
     sistema disse ALTA, o período crítico começou em X% das vezes".
2. **Dispersão (previsão do tempo):** quantas horas das próximas 48h têm previsão de
   condições desfavoráveis à dispersão: noite com vento fraco e céu limpo, que é a assinatura
   da inversão térmica.

**Risco de concentração** (cartão principal do app):

- **alto**: período crítico ou alerta de início, com dispersão desfavorável;
- **moderado**: período crítico ou alerta de início, com dispersão favorável ou sem previsão;
- **baixo**: sem período crítico nem alerta.

Um alerta de início é emitido quando a probabilidade passa do limiar de aviso, escolhido por
F1 só com os dados de treino.

## O que mudou em relação à V2.4

| V2.4 | V3 |
|---|---|
| 3 níveis (pré-alerta 48h por regra, alerta 24h por modelo, fim fora do produto) | 1 alerta de despacho: início em até 48h, com faixa de confiança |
| Plano do ONS como atributo principal | Removido (veto dos mentores) |
| 4 cenários × variáveis `ALERTA_*` | 1 cenário fixo no `config.py`: horizonte 48h, ONS com 36h de atraso (48h até 11/12) |
| Clima só observado | Clima observado + **previsão do tempo já emitida** (Open-Meteo Previous Runs) |
| Índice de dispersão só com o clima de agora | **Dispersão prevista para 48h**, combinada com o despacho no **risco de concentração** (Passo 13) |
| Calendário de t | Calendário de t + feriados e dias úteis dos próximos 2 dias + sazonalidade contínua |
| Seleção por F1 | Seleção por **Brier** (qualidade da probabilidade), com calibração transferida entre dobras |
| `train.py` + `train_mudancas.py` | Um único `train.py` |
| App lia `app_data/` gerado pelo `preparar_app.py` | App lê `models/modelo_alerta.joblib` direto |

**Arquivos que saem:** `ingest_despacho.py`, `despacho.py`, `analise_despacho.py`,
`train_mudancas.py`, o `train.py` antigo (estado em T+H) e o `preparar_app.py`. Os
resultados antigos continuam no README da V2.4 como histórico.

**Arquivos novos ou reescritos (pasta `claude/v3/` do projeto):** `config.py`,
`ingest_previsao.py`, `features.py`, `train.py`, `calibracao.py`,
`teste_vazamento_previsao.py`, `teste_fumaca.py`, `app.py`, `app_logica.py`,
`registrar_previsao.py`, `APP.md`, `README.md`, `dvc.yaml`, `pyproject.toml`.

**Inalterados:** `ingest.py`, `ingest_clima_hidro.py`.

## Como rodar

```bash
uv sync
uv run python ingest.py               # ONS: geração, carga, CMO
uv run python ingest_clima_hidro.py   # ONS: EAR, ENA + clima observado
uv run python ingest_previsao.py      # previsões já emitidas (2024+), inclusive vento a 10 m
uv run python teste_vazamento_previsao.py   # deve imprimir "sem vazamento: OK"
uv run python features.py
uv run python train.py
uv run streamlit run app.py           # painel da UBS (ver APP.md)
uv run mlflow ui
```

Com DVC: `dvc repro`.

## Previsão do tempo sem vazamento

A API devolve, para cada hora τ, `<variável>_previous_dayN`, que é o valor previsto
N × 24h antes de τ. Na hora t:

- janela (t, t+24h]: rodada de 2 dias antes. Cada hora τ foi prevista em τ − 48h ≤ t − 24h;
- janela (t+24h, t+48h]: rodada de 3 dias antes, também prevista até t − 24h.

A folga de 24h cobre o tempo de publicação das rodadas. Um `assert` em
`features.atributos_previsao` impede configurar uma rodada mais recente que isso, e o
`teste_vazamento_previsao.py` confirma que alterar previsões ainda não publicadas não muda
os atributos nem a dispersão prevista.

**Atributos do modelo de despacho** (`prev_*`):

- temperatura média prevista nos polos térmicos (Candiota);
- chuva média prevista;
- vento a 100 m previsto nos polos eólicos (Osório e Santa Vitória do Palmar);
- vento a 10 m previsto em Candiota.

Cada um é calculado para 0–24h e 24–48h à frente.

**Camada de dispersão** (`disp_prev_*`, **fora** do modelo de despacho):

- horas desfavoráveis previstas: as três condições juntas, ou seja, vento a 10 m < 9 km/h,
  amplitude térmica de 24h > 10 °C e noite;
- índice máximo previsto.

Também é calculada para 0–24h e 24–48h. A dispersão é desfavorável com ≥ 6 horas
desfavoráveis numa das janelas. Os parâmetros ficam no `config.py`.

**Antes de 2024** o arquivo de previsões não existe. Os atributos ficam vazios e
`previsao_sem_dado = 1`; o Random Forest trata valores vazios sozinho. A dispersão fica
"sem previsão".

## Como ler o resultado (`features.py` e `train.py`)

O `features.py` imprime a **% de horas com dispersão desfavorável** e a **concordância entre o
índice previsto e o observado**. Se a dispersão desfavorável ficar acima de ~60% ou abaixo de
~5% das horas, a camada não discrimina. Nesse caso, rever os parâmetros sem olhar o teste.

O `train.py` imprime uma tabela do produto contra a comparação e as faixas de confiança.
Também grava:

- `models/modelo_alerta.joblib`: o produto que o app lê;
- `models/alerta_metadata.json`: métricas do teste e faixas (vai para o Git);
- `artifacts/comparativo.csv`: os 7 candidatos (regra, Random Forest, logística enxuta e
  logística completa, cada modelo com 2 janelas);
- `artifacts/faixas_produto.csv`: horas, acerto e eventos por faixa;
- `artifacts/confiabilidade_teste.png`: curva de confiabilidade (pontos perto da diagonal
  indicam probabilidade bem calibrada);
- `artifacts/importancias_random_forest__*.csv`: mostra se a previsão do tempo pesa no
  despacho.

Os inícios do teste são contados pelo **estado real** (coluna `estado_critico_real`, que
nunca é atributo). O script também imprime `positivos_ja_criticos_pct`: a fração das horas
calmas com alvo 1 em que o período já tinha começado de verdade, mas o ONS ainda não tinha
publicado.

**Critérios para dizer que o ML vale a pena:**

1. **Brier skill > 0** e Brier menor que o da regra de proximidade calibrada;
2. faixas bem separadas: "alta" acerta muito mais que "baixa";
3. avisos falsos por mês no máximo iguais aos da regra.

Se só o critério 2 passar, o argumento para a apresentação é o índice de confiança, não
a contagem de avisos. A página *Sobre o modelo* do app mostra os três critérios.

## Pendências

- **Rodar o Passo 13 nos dados reais:** `ingest_previsao.py` (baixa de novo os meses sem
  `wind_speed_10m`), `features.py`, `train.py`. Conferir se `wind_speed_10m_previous_day3`
  veio, a % de dispersão desfavorável e a concordância previsto × observado.
- **Validação externa da dispersão:** cruzar os dias de risco alto com os relatórios de SO₂
  das estações de Candiota (IBAMA). A concentração em si não é medida pelo sistema.
- **App no navegador:** as cinco páginas rodaram sem erro no testador do Streamlit em 14/12
  (Passo 13), mas o layout novo, com o cartão de risco e a faixa de risco nos gráficos, ainda
  não foi visto.
- **Alvo e atraso:** decidir como apresentar as horas "calmas" que já estão críticas de
  verdade (ver o achado no Passo 8).
- **Publicação do app:** decidir se joblib e `data/processed/` vão para o Git (Streamlit
  Cloud) ou se o app roda só localmente.
- ~~Calibração isotônica em degraus~~: desde 11/12 o `train.py` testa isotônica e sigmoide e
  escolhe pelo Brier da validação (Passo 9b).
- ~~Contagem de avisos pelo estado conhecido~~: corrigido em 11/12 (Passo 8).
- ~~Primeira coleta real~~: feita em 11/12 (Passo 9a).
