# Contexto do projeto para a equipe — Alerta Termelétrico RS (V3)

> Documento de integração. Leia antes de mexer no código ou nos dados.
> Estado em **14/12/2026**. Atualize a seção "Histórico de decisões" quando decidir algo novo.
> Os arquivos de código da V3 estão na pasta `claude/v3/` do projeto.

---

## 1. Em uma frase

Avisar as UBSs da **região de Candiota (RS)**, com até **48h** de antecedência, sobre a
**possibilidade de concentração de poluentes perto do solo**, para que se preparem para um
possível aumento de casos respiratórios.

**Risco de concentração = despacho × dispersão** (desde 14/12, Passo 13):

- **despacho:** a geração das usinas a carvão de Candiota (Candiota III e Pampa Sul, ~94% da
  geração fóssil do RS) está ou vai entrar num **período crítico**? É prevista pelo modelo;
- **dispersão:** a **previsão do tempo** indica noite com vento fraco e céu limpo (condição de
  inversão térmica), quando a poluição fica presa perto do chão?

**Desde 11/12 o alerta é só de Candiota** (Passo 10): a UTE Canoas é a diesel e fica desligada
96% do tempo. Os resultados reais das 1ª e 2ª rodadas, na seção 2, ainda são do RS inteiro.

**O que o sistema prevê:** geração em MWmed (indicador operacional de emissões) e condições de
dispersão.
**O que NÃO faz:** medir a concentração de poluentes ou prever crises clínicas.

Requisitos do desafio (CBL RIA 26): ML no centro, sem LLM como solução, dados coletados
pela equipe, LGPD, Python + uv + Ruff + Git/GitHub + MLflow.

**Produto (V3):** o cartão principal do app mostra o **risco de concentração** (alto /
moderado / baixo) e a **dispersão prevista** (horas desfavoráveis nas próximas 24h e 24–48h).
Abaixo vem o cartão do despacho: em hora calma, a **probabilidade calibrada** de o período
crítico começar em até 48h, a **faixa de confiança** (baixa < 30%, média 30–60%, alta ≥ 60%) e
o **acerto histórico da faixa** no teste. Ver `APP.md`.

**Equipe e frentes:**

| Pessoa | Frente |
|---|---|
| Felipe | dados e coleta |
| João | modelo e avaliação |
| Juliano | app |
| Marina | qualidade e auditoria |
| Thirza | saúde, documentação e apresentação |

---

## 2. Resultado atual (o que apresentar)

**Dados reais, 1ª rodada (11/12; atraso de 48h, isotônica; teste de 04/03 a 07/12/2026, 18 inícios):**

| | Random Forest | Regra de proximidade |
|---|---|---|
| Brier | 0,144 (skill +0,23) | **0,120** (skill +0,36) |
| Avisos confirmados | 10/41 (24%) | 9/29 (31%) |
| Avisos falsos/mês | 3,4 | **2,2** |
| Acerto da faixa alta / média / baixa | 77% / 11% / 10% | — |

**Nenhum dos três critérios passou** (Brier menor que o da regra; faixas bem separadas;
avisos falsos ≤ regra). 64% das horas calmas com alvo 1 já estavam críticas de verdade.
Mensagem para a apresentação, se a 2ª rodada confirmar: com os dados abertos atrasados, o
ML não supera a regra simples; **o gargalo é o acesso aos dados, não o modelo**.

**2ª rodada (11/12; atraso de 36h, sigmoide escolhida pela validação):**

| | Random Forest | Regra | Intervalo de 90% |
|---|---|---|---|
| Brier | 0,122 | **0,100** | RF melhor em só 10% dos sorteios |
| Avisos confirmados | 10/41 | 9/29 | RF 15–37%; regra 19–46% |
| Faixa alta / baixa | 76% / 8% | — | 63–89% / 2–17% |

Reduzir o atraso melhorou os dois métodos; o modelo continua sem superar a regra. A faixa
alta separa bem da baixa. Mensagem: **o gargalo é o acesso aos dados, não o modelo.**

**3ª rodada (11/12, só Candiota, Passo 10c):**

| | Random Forest | Regra | Intervalo de 90% |
|---|---|---|---|
| Brier | 0,108 | 0,11 | empate: RF melhor em 33% dos sorteios |
| Avisos confirmados / falsos por mês | 6/35 / 3,2 | 5/21 / **1,8** | |
| Faixa baixa / média / alta | 9% / 71% / 89% | — | 4–16% / 50–84% / 70–100% |

Critério 2 passa com folga; 1 e 3 não. Na validação o RF foi pior que prever a taxa média
(CV Brier 0,241 × 0,234): resultado instável entre períodos.

**Produto final do despacho (5ª rodada, Passos 11–12):** média de 24h calibrada, escolhida por
ter o menor Brier na validação (0,200). No teste: Brier 0,11 (igual ao Random Forest, melhor em
67% dos sorteios), 1,8 aviso falso/mês (RF: 3,2), faixas baixa 10% / média 59% / alta 90%.
Mensagem: **testamos do complexo ao simples; venceu o simples, porque o limite está nos dados.**

**Camada de dispersão (14/12, Passo 13):** a previsão do tempo não ajudou a prever o despacho,
mas é ela que diz se a poluição fica perto do chão. Mensagem para a apresentação: **o modelo
prevê quando a usina vai gerar; a previsão do tempo diz se essa geração vai ficar no ar que as
pessoas respiram.**

**6ª rodada (14/12, dados reais, Passo 13a):**

- **Despacho:** mesmo produto (média de 24h calibrada, CV Brier 0,198). No teste, Brier 0,11
  contra 0,14 da logística enxuta (produto melhor em 100% dos sorteios), 1,77 aviso falso por
  mês contra 5,20, e faixas baixa 10% / média 56% / alta 90%.
- **Dispersão:** desfavorável em 37,6% das horas com previsão. Comparada ao clima observado,
  a previsão pega 65% das horas desfavoráveis (sensibilidade), e 37% das horas que ela marca
  se confirmam (precisão). Ou seja, erra para o lado da cautela.

Depois da 1ª rodada vieram as mitigações do Passo 9b (atraso de 36h, calibração escolhida pela
validação, intervalos de 90%). Como foram decididas depois de ver o teste, a avaliação limpa
é a **auditoria diária** a partir de agora.

**Teste de fumaça (sintético, 14/12):** Random Forest com Brier skill +0,78 contra −0,03 da
regra; sem vazamento, inclusive na dispersão prevista; os três níveis de risco aparecem no app.
Só prova que o código funciona.

**Contagem de avisos corrigida em 11/12:** os inícios do teste agora são contados pelo estado
**real** (sem o atraso do ONS). Antes, pelo estado conhecido, cada evento aparecia 48h depois do
início de verdade, o que podia inflar avisos confirmados e antecedência. Brier e faixas não
mudam. O `train.py` agora informa também `positivos_ja_criticos_pct` (ver seção 8).

**Histórico para o slide de evolução (V2.4, com o plano do ONS):**

| Cenário (alerta de início, 24h) | Avisos confirmados | Falsos/mês |
|---|---|---|
| ONS em dia — Random Forest + plano | 18/26 (69%) | 0,9 |
| ONS em dia — regra simples | 17/30 (57%) | 1,5 |
| 48h de atraso — Random Forest + plano | 17/29 (59%) | 1,3 |
| 48h de atraso — regra simples | 17/29 (59%) | 1,3 |

Com o atraso real, o modelo empatava com a regra. Depois o plano do ONS foi vetado, o que
motivou a V3: previsão do tempo e calendário no lugar do plano, e um índice de confiança.

---

## 3. Como o pipeline funciona

```
ingest.py ──────────────┐   geração por usina, carga, CMO (ONS)
ingest_clima_hidro.py ──┤   EAR, ENA (ONS) + clima observado Candiota/Canoas (Open-Meteo)
ingest_previsao.py ─────┤   previsões já emitidas, 3 polos (Open-Meteo Previous Runs)
                        ▼
                 data/raw/  (+ ingestion_manifest.json com SHA-256)
                        │
teste_vazamento_previsao.py   (previsão ainda não publicada não pode mudar atributo nem dispersão)
                        │
features.py ────────────┤   ONS com 36h de atraso, atributos, dispersão prevista, estado, alvo,
                        │   treino/purga/teste
                        ▼
   data/processed/dataset_rs_alerta.csv + horas_recentes.csv + cleaning_history.json
                        │
train.py ───────────────┤   regra × Random Forest × logística, calibrados; seleção por Brier
                        ▼
   models/modelo_alerta.joblib + alerta_metadata.json, artifacts/, MLflow (mlruns/)
                        │
        ┌───────────────┴──────────────┐
        ▼                              ▼
app.py (Streamlit)            registrar_previsao.py ──► auditoria/previsoes.csv (Git)
risco = despacho × dispersão
```

| Arquivo | Para que serve | Quando mexer |
|---|---|---|
| `config.py` | **Todos os parâmetros** (horizonte, limiar, atraso, faixas, calibração, dispersão) | Sempre que quiser mudar um número |
| `ingest_previsao.py` | Previsões já emitidas (rodadas de 2 e 3 dias antes) | Novas variáveis ou polos de previsão |
| `features.py` | Dataset: limpeza, junção, atraso, atributos, dispersão prevista, estado, alvo, divisão; horas recentes | Novas variáveis ou regras de limpeza |
| `train.py` | Modelos, calibração, limiar de aviso, faixas, métricas do teste | Novos modelos ou métricas |
| `calibracao.py` | `Calibrador` e `faixa_de` (o joblib precisa deles) | Novo método de calibração |
| `app_logica.py` / `app.py` | Regras do painel (inclusive o risco de concentração) / interface Streamlit | Telas e textos |
| `registrar_previsao.py` | Confere modelo × dados e grava a previsão atual | Formato da auditoria |
| `testes/teste_fumaca.py` | Pipeline inteiro em dados sintéticos (CI) | Quando mudar a estrutura dos dados |

---

## 4. Começando (setup)

Ver `CONTRIBUTING.md` para Git, branches e PRs.

```bash
git clone <repo> && cd alerta-rs-v3
uv sync
uv run pre-commit install
uv run python testes/teste_fumaca.py        # confere a instalação (~2 min, sem internet)
uv run python ingest.py
uv run python ingest_clima_hidro.py
uv run python ingest_previsao.py
uv run python teste_vazamento_previsao.py   # deve imprimir "sem vazamento: OK"
uv run python features.py
uv run python train.py
uv run streamlit run app.py                 # http://localhost:8501
uv run mlflow ui                            # http://127.0.0.1:5000
```

**Rotina diária de auditoria** (à noite): coleta → `features.py` → `train.py` →
`registrar_previsao.py` → commit do `auditoria/previsoes.csv`. Detalhes no `APP.md`.

Resultados: `models/alerta_metadata.json`, `artifacts/comparativo.csv`,
`artifacts/faixas_produto.csv`, `artifacts/confiabilidade_teste.png`,
`artifacts/importancias_*.csv`, o MLflow e, para a dispersão, as chaves
`dispersao_prevista` e `dispersao_prevista_vs_observada` do `cleaning_history.json`.

**Atenção:**

- Um dataset gerado antes de 11/12 não tem a coluna `estado_critico_real`; o `train.py`
  recusa e pede para rodar o `features.py` de novo.
- Previsões baixadas antes de 14/12 não têm `wind_speed_10m`. O `ingest_previsao.py` baixa
  de novo os meses que não têm; até lá a dispersão fica "sem previsão".

---

## 5. Regras da equipe

1. **Parâmetros só no `config.py`.**
2. **Antes de commitar:** `uv run ruff check . && uv run ruff format .` (o pre-commit faz isso).
3. **Não commitar dados nem modelos.** Exceções versionadas: `ingestion_manifest.json`,
   `cleaning_history.json`, `models/alerta_metadata.json` e `auditoria/previsoes.csv`.
4. **Nunca escolher nada olhando o teste.** Modelo, janela, calibração, limiar de aviso e
   faixas são decididos com a validação walk-forward dentro do treino. Os parâmetros da
   dispersão foram fixados pelo conhecimento do problema.
5. **Checklist anti-vazamento para qualquer variável nova:**
   - Na hora t, esse valor já existiria no mundo real? (publicação, atraso de 36h do ONS,
     revisões)
   - É calculado só com o passado (`shift`, `rolling` sem `center`)?
   - Foi calculado na grade horária contínua, antes do `dropna`?
   - Teste rápido: alterar o futuro não pode mudar o valor da variável em t.
   - Se é só para avaliação (como `estado_critico_real`) ou para o aviso e não para o modelo
     (como `disp_prev_*`), está em `COLUNAS_FORA_DO_MODELO`?
6. **Compare sempre com a regra de proximidade.** Um modelo que não bate a regra não entra
   no produto.
7. Ao concluir algo, registre a decisão na seção 7 e um passo novo no `PASSO_A_PASSO.md`.
8. **Rode comandos um por vez** e confira a saída antes do próximo.

---

## 6. Dados — o que é preciso saber

| Fonte | Dataset | Observações |
|---|---|---|
| ONS | `geracao-usina-2` (horária, por usina) | Base do alvo: soma das usinas de Candiota (`USINAS_ALVO`). Arquivo mensal, atualizado ao longo do mês |
| ONS | `cmo-semi-horario`, `carga-energia`, `ear-diario-subsistema`, `ena-diario-subsistema` | Séries diárias entram com +1 dia de defasagem, além das 36h de atraso |
| Open-Meteo | Arquivo histórico + API de previsão (só horas passadas) | Clima observado; o modelo usa só Candiota (Canoas ainda é coletado) |
| Open-Meteo | Previous Runs API (`previsao_<polo>.csv`) | Previsão como era conhecida na época, rodadas de 2 e 3 dias antes; de jan/2024 em diante |

**Tratamentos já decididos (não refazer):**

- Usinas fósseis do RS com valor vazio, por usina: lacuna ≤ 6h repete o último valor; até
  7 dias vira NaN se a usina gerava e 0 se estava parada; > 7 dias = fora de operação (0).
- CMO preenchido para frente até 24h; demais horárias 6h; diárias 72h.
- **Atraso de 36h do ONS** (medido; era 48h até 11/12): na hora t, geração, CMO, carga, EAR e
  ENA só até t − 36h. Clima observado, previsão do tempo e calendário não atrasam.
- **Previsão do tempo:** janela (t, t+24h] pela rodada de 2 dias antes; (t+24h, t+48h] pela de
  3 dias antes. As duas foram emitidas até t − 24h (folga para a publicação). Antes de 2024
  os atributos ficam vazios e `previsao_sem_dado = 1`.
- **Polos de previsão:**
  - Candiota: temperatura e, desde 14/12, vento a 10 m para a dispersão;
  - eólicos (Osório e Santa Vitória do Palmar): vento a 100 m;
  - chuva: média dos três polos.

  Canoas saiu em 11/12.
- **Dispersão prevista (14/12):** mesma regra do índice observado, com 1 ponto para cada
  condição: vento a 10 m < 9 km/h, amplitude térmica de 24h > 10 °C e noite (20h–08h).
  - Hora desfavorável: índice = 3, as três condições juntas.
  - Dispersão desfavorável: ≥ 6 horas desfavoráveis em 0–24h ou 24–48h.
  - Colunas `disp_prev_horas_*` e `disp_prev_max_*`.
- **Alvo:** soma das usinas com "CANDIOTA" ou "PAMPA SUL" no nome (`USINAS_ALVO`), coluna
  `candiota_termica_mw`. O ONS usa duas grafias para as mesmas usinas.

**Colunas do dataset que não são atributo** (`COLUNAS_FORA_DO_MODELO`): `din_instante`,
`conjunto`, `estado_critico_agora`, `estado_critico_real`, `alvo_inicio_48h`,
`sul_termica_fossil_mw` (contém Candiota), `sul_nuclear_mw`, `sul_ear_ear_max_subsistema` e as
quatro `disp_prev_*` (camada de dispersão: decidem o aviso, não o despacho).

---

## 7. Histórico de decisões (e por quê)

**V3 (03/12 em diante)**

| Decisão | Motivo |
|---|---|
| Plano de despacho do ONS **removido** (03/12) | Vetado pelos mentores |
| Um produto só: **início em até 48h** com índice de confiança (03/12) | Sem o plano, o alerta de 24h perdia a vantagem; três níveis e quatro cenários deixavam o projeto complexo demais |
| Um cenário fixo no `config.py`, sem variáveis `ALERTA_*` (03/12) | Em 02/12 um cenário sobrescreveu o dataset oficial |
| **Previsão do tempo já emitida** como atributo (03/12) | Informação sobre o futuro que é pública, não é do ONS e não atrasa |
| Seleção por **Brier** com calibração transferida entre dobras (03/12) | O produto agora é uma probabilidade; o Brier mede a qualidade dela |
| Faixas 30% e 60% fixadas **antes** do teste (03/12) | A UBS vê o acerto medido da faixa, não a probabilidade bruta |
| `calibracao.py` separado do `train.py` (04/12) | Classe definida num script vai para o joblib como `__main__.Calibrador`, que o app não abre |
| App lê o joblib direto; `preparar_app.py` removido (04/12) | Uma etapa a menos; o app confere o Brier com o `alerta_metadata.json` |
| Inícios do teste contados pelo **estado real** (11/12) | Pelo estado conhecido, cada evento aparecia 48h atrasado e a antecedência saía sempre 48h |
| Métrica `positivos_ja_criticos_pct` no teste (11/12) | Mostra quanto do alvo é período que já começou mas o ONS ainda não publicou |
| Produto = **candidato de menor Brier na validação**; hoje, a média de 24h calibrada (11/12) | Foi a melhor e a única abaixo da referência na validação (0,200 × 0,234); Random Forest e logísticas ficaram acima |
| Candidato: **regressão logística enxuta** com 5 variáveis fixadas no `config.py` (11/12) | O Random Forest com 74 atributos empatou com a regra e foi instável na validação; poucas variáveis, escolhidas pelo conhecimento do problema |
| Alerta **só de Candiota**; Canoas e Uruguaiana fora (11/12) | Diagnóstico: Candiota = 94% da geração fóssil do RS; Canoas (diesel) desligada 96% do tempo. Decisão de escopo |
| Atraso do ONS de 48h para **36h** (11/12) | Medido nas fontes: 36h em 02/12, 35h em 11/12. Decidido depois de ver o teste, mas é um fato, não um ajuste |
| Calibração isotônica **ou** sigmoide, a de menor Brier na validação (11/12) | A faixa média ficou mal calibrada no teste; a escolha é feita só com o treino |
| Intervalos de 90% no teste por blocos de 7 dias (11/12) | Com 18 inícios, porcentagens soltas enganam |
| Modelo congelado e auditoria diária desde 11/12 | O teste já foi visto: a auditoria é a avaliação limpa que sobra |
| Foco do produto: **possibilidade de concentração de poluentes** = despacho × dispersão (14/12) | O despacho é condição; a dispersão decide se a poluição fica perto das pessoas. A previsão do tempo ganha papel direto |
| **Dispersão prevista** fora do modelo de despacho (`COLUNAS_FORA_DO_MODELO`) (14/12) | Inversão térmica não faz a usina gerar mais; a dispersão entra na decisão do aviso, não na previsão do despacho |
| Hora desfavorável = as três condições juntas; dispersão desfavorável = ≥ 6 horas numa janela (14/12) | Assinatura da inversão radiativa (noite calma e de céu limpo). Com "≥ 2 condições", a camada ficou ligada 100% do tempo no fumaça. Fixado sem olhar resultado |
| Concentração (CAMS) **não** usada como alvo (14/12) | ~45 km de resolução, inventário de emissões com médias mensais (não responde ao despacho real) e sem arquivo de previsões já emitidas |

**Herdadas da V2 (continuam valendo)**

| Decisão | Motivo |
|---|---|
| Limiar de decisão por **F1**, não F2 | Com ~50% de positivos, o F2 levava a alertar 99% do tempo |
| HistGradientBoosting fora | Escolhia limiares de 0,003–0,05 e gerava até 4× mais alarmes falsos |
| Regressão logística como alternativa | Mostra se o problema é linear (na V2.4 não era) |
| Vazios das usinas tratados por usina | Zerar derrubava o total; descartar apagava 7 meses |
| "Dia crítico" pela **média de 24h** | A série horária oscila no limiar (42% dos períodos < 6h) |
| Avisos a < 12h um do outro contam como um | Uma UBS não recebe um aviso novo a cada poucas horas |
| Fim do período crítico fora do produto | Nenhum modelo superou a regra simples |
| Auditoria prospectiva versionada no Git | O horário do commit prova que a previsão veio antes do resultado |

---

## 8. Limitações conhecidas

- **Concentração não é medida.** Não há medição pública horária de poluentes perto de
  Candiota. O risco é uma combinação de geração e de uma regra de dispersão. Para uma
  validação externa, há estações de SO₂ em Candiota com relatórios no site do IBAMA (PDF, não
  API).
- **Dispersão é uma heurística.** Vento fraco, amplitude térmica alta e noite indicam
  condições de inversão, mas não a comprovam (não há sondagem vertical da atmosfera).
- **O alvo mistura antecipação e atraso de publicação.** O estado "calmo" é o conhecido (com
  36h de atraso). Numa parte das horas calmas o período já começou de verdade; o alvo é 1 e o
  modelo acerta sem antecipar nada. O `train.py` mede essa fração (`positivos_ja_criticos_pct`;
  44% no fumaça). Na apresentação, dizer "período crítico em curso ou começando em até 48h".
- **Poucos eventos no teste:** trate as porcentagens como aproximadas.
- **Previsão do tempo só a partir de 2024.**
- **Mudança de regime:** a geração fóssil do RS passou a operar alta a partir de 2024 T4.
- **Revisões:** o ONS pode revisar os dados depois de publicar.
- **Calibração:** o calibrador é ajustado em previsões de modelos treinados com menos dados que
  o modelo final; conferir a curva de confiabilidade no teste.
- **App no navegador:** as cinco páginas rodaram sem erro no testador do Streamlit em 14/12,
  mas o layout novo (cartão de risco) ainda não foi visto por alguém da equipe.

---

## 9. Próximos passos

| # | Tarefa | Responsável | Situação |
|---|---|---|---|
| 7 | Coleta real e conferência das colunas da API | Felipe | `wind_speed_10m` coletado em 14/12; **atualizar o ONS (`ingest.py`): estava 106h atrasado** |
| 8 | `features.py` + `train.py` nos dados reais | João | 6ª rodada feita em 14/12 (Passo 13a): produto mantido; dispersão desfavorável em 37,6% das horas |
| 9 | Conferir o app no navegador | Juliano | conferir o cartão de risco e a faixa de risco nos gráficos |
| 10 | Auditoria prospectiva diária | Marina | em andamento; desde 14/12 registra risco e dispersão |
| 11 | Confirmar a previsão do tempo com os mentores; slides | Thirza | levar o enquadramento "risco de concentração = despacho × dispersão" |
| — | Validação externa da dispersão: dias de risco alto × relatórios de SO₂ de Candiota (IBAMA) | Thirza / Marina | pendente |
| — | Decidir se o app vai para o Streamlit Cloud (versionar joblib e CSVs) ou roda só localmente | equipe | pendente |
| — | Validação de saúde: cruzar alertas com internações (DATASUS SIH-SUS, D+1 a D+3) | Thirza | pendente |

---

## 10. Glossário

| Termo | Significado |
|---|---|
| **ONS** | Operador Nacional do Sistema Elétrico: decide quais usinas geram e quanto |
| **CMO** | Custo marginal de operação; sinal de preço da energia |
| **EAR / ENA** | Energia armazenada nos reservatórios / energia natural afluente (chuva) |
| **Estado conhecido** | Período crítico ou calmo pelo último dado publicado do ONS (36h atrás) |
| **Estado real** | O mesmo, calculado sem o atraso; só para avaliação |
| **Calibração** | Ajuste que faz "70%" significar "aconteceu em ~70% das vezes" |
| **Brier** | Erro quadrático médio da probabilidade (menor = melhor) |
| **Brier skill** | Ganho sobre prever sempre a taxa média (> 0 = melhor) |
| **Faixa de confiança** | Baixa, média ou alta, pela probabilidade calibrada |
| **Regra de proximidade** | Referência sem ML: quanto mais perto do limiar está a média de 24h, maior o risco |
| **Walk-forward** | Validação em blocos de tempo sucessivos, treinando só com o passado |
| **Purga** | Intervalo de 168h entre treino e teste para evitar vazamento |
| **Previous Runs** | API do Open-Meteo com a previsão como era conhecida N dias antes |
| **Auditoria prospectiva** | Registrar a previsão antes do resultado e conferir depois |
| **Inversão térmica** | Camada de ar quente acima de ar frio perto do solo, comum em noites calmas e de céu limpo; prende a poluição perto do chão |
| **Dispersão prevista** | Horas das próximas 48h com previsão de condições de inversão (vento fraco + amplitude alta + noite) |
| **Risco de concentração** | Despacho × dispersão: alto, moderado ou baixo |

---

## 11. Usando o Claude neste projeto

Os arquivos de código mais recentes estão em `claude/v3/`. Ao pedir ajuda, diga qual arquivo
está usando e mande o `cleaning_history.json` ou o `alerta_metadata.json` quando a pergunta
for sobre resultados. O fluxograma atualizado é o
`Fluxograma e Dicionário de Variáveis do Dataset (V3) — RS.pdf`. Ele ainda não tem a camada
de dispersão do Passo 13.
