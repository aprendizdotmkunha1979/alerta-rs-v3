# Passo a passo da V3

Diário de construção da V3. Cada passo corresponde a um commit no Git: `git log` mostra a
mesma sequência. Ao continuar o trabalho, acrescente um passo novo no fim e faça o commit
junto.

---

## Passo 0 — Por que uma versão nova (03/12/2026)

**Situação da V2.4:**

- três níveis de aviso (pré-alerta de 48h, alerta de 24h, fim do período);
- quatro cenários controlados por variáveis `ALERTA_*`;
- cerca de 13 scripts.

**O que motivou a V3:**

1. **O plano de despacho do ONS foi vetado pelos mentores.** Era o atributo que dava
   vantagem ao modelo de 24h. Com o plano fora, essa vantagem desaparece.
2. **Com o atraso real de 48h dos dados abertos do ONS**, o Random Forest de 24h já
   empatava com a regra simples (17/29 avisos confirmados e 1,3 falso/mês, nos dois).
3. **O projeto ficou complexo demais para o que entrega.** Um cenário de hora do plano
   sobrescreveu o dataset oficial em 02/12.

**Decisão da equipe:** um produto só, que é o alerta de **início** do período crítico em
**até 48h** feito por um **Random Forest calibrado**. Ele usa **previsão do tempo** e
**calendário**, e mostra à UBS um **índice de confiança** (faixa baixa, média ou alta,
com a taxa de acerto histórica de cada faixa).

**O que sai em relação à V2.4:**

| Sai | Motivo |
|---|---|
| `ingest_despacho.py`, `despacho.py`, `analise_despacho.py` | plano do ONS vetado |
| `train_mudancas.py` e o `train.py` antigo (estado em T+H) | substituídos por um único `train.py` |
| Alerta de 24h e modelo de fim do período | fora do novo escopo; o fim já estava fora do produto |
| Variáveis de ambiente `ALERTA_*` | um cenário só, fixado no `config.py` |

---

## Passo 1 — Estrutura base

**O que foi feito:**

- pasta nova `alerta-rs-v3/` com repositório Git próprio (branch `main`);
- `pyproject.toml` com as mesmas dependências da V2.4 e versão 3.0.0. Ruff configurado
  com as regras da equipe;
- `config.py` como fonte única de parâmetros, já com:
  - horizonte de 48h;
  - atraso de 48h do ONS;
  - polos de previsão do tempo (2 térmicos e 2 eólicos);
  - método de calibração;
  - cortes das faixas de confiança: 30% e 60%;
- `.gitignore`: dados, modelos e MLflow fora do Git. O manifesto de ingestão e o histórico
  de limpeza continuam versionados;
- `README.md` com o produto, a forma de executar e as regras da equipe;
- pastas `data/raw`, `data/processed`, `models`, `artifacts`, `auditoria` e `testes`.

**Por quê:** começar com os parâmetros num lugar só evita o problema de 02/12 (variável de
cenário esquecida no terminal).

---

## Passo 2 — Coleta dos dados

**O que foi feito:**

| Script | Fonte | O que traz |
|---|---|---|
| `ingest.py` | ONS (dados abertos, CKAN) | geração por usina, carga, CMO. Igual à V2.4 |
| `ingest_clima_hidro.py` | ONS + Open-Meteo | EAR, ENA e clima **observado** de Candiota e Canoas. Igual à V2.4, só com o docstring atualizado |
| `ingest_previsao.py` | Open-Meteo **Previous Runs API** | **novo**: previsão do tempo **como era conhecida na época** |

Os três registram arquivo, URL e SHA-256 no mesmo `data/raw/ingestion_manifest.json`.

**Previsão do tempo, em detalhe:**

- Para cada hora τ, a API devolve `<variável>_previous_dayN`, que é o valor previsto
  N × 24h antes de τ. São usadas as rodadas de **2 e 3 dias antes**.
- Variáveis:
  - temperatura a 2 m;
  - chuva;
  - vento a 100 m, a altura das turbinas.
- Polos:
  - térmicos: Candiota e Canoas;
  - eólicos: Osório e Santa Vitória do Palmar.

  Vento forte nos parques tende a reduzir o despacho térmico.
- Período: de 01/2024 (início do arquivo de previsões na maioria dos modelos) até
  **depois de amanhã**. A previsão para amanhã emitida ontem já existe hoje e serve para
  a previsão atual.
- Os dados ficam numa pasta própria, `data/raw/previsao_clima_rs/`, separada do clima
  observado.

**Por quê:** sem o plano do ONS, o modelo precisa de informação sobre o futuro que **não
atrase** nem seja do próprio ONS. A previsão do tempo é pública, sai antes do fato e
afeta a demanda (temperatura), a hidrologia (chuva) e a eólica (vento).

**A conferir na primeira execução real:**

- se a API aceitou `start_date`/`end_date`;
- se `wind_speed_100m_previous_day3` veio preenchido. Se não veio, trocar por
  `wind_speed_10m` em `VARIAVEIS_PREVISAO` no `config.py`.

---

## Passo 3 — Dataset (`features.py`) e teste de vazamento

**O que foi feito em relação ao `features.py` da V2.4:**

- **Saiu:**
  - o plano do ONS e seu tratamento (`plano_sem_dado`, valor −1);
  - o alvo antigo "estado em T+H";
  - os sufixos de cenário nos nomes de arquivo.
- **Alvo único:** `alvo_inicio_48h`. Nas horas **calmas**, vale 1 se a média real de 24h
  passa do limiar em algum momento das próximas 48h. Nas horas já críticas fica vazio,
  porque o modelo não treina nelas.
- **Atraso de 48h fixo:**
  - geração, CMO, carga, EAR e ENA entram com valor de t − 48h;
  - clima observado e previsão do tempo não atrasam.
- **Novos atributos de previsão** (`prev_*`), para 0–24h e 24–48h à frente:
  - temperatura média prevista nos polos térmicos;
  - chuva média prevista;
  - vento a 100 m previsto nos polos eólicos.
- **Previsão ausente** (antes de 2024): os atributos ficam vazios e
  `previsao_sem_dado = 1`, sem derrubar a linha. O Random Forest aceita valores vazios.
- **Calendário ampliado:**
  - feriados e dias úteis dos **próximos 2 dias**, que já são conhecidos;
  - sazonalidade contínua (seno e cosseno do dia do ano).
- **Mantidos sem mudança:**
  - tratamento por usina dos vazios;
  - preenchimento só para frente e com limite;
  - limiar calculado só no treino;
  - purga de 168h;
  - `cleaning_history.json`;
  - `horas_recentes.csv` para a previsão atual.

**Regra anti-vazamento da previsão do tempo:**

- Na hora t, a janela (t, t+24h] usa a rodada de 2 dias antes. Cada hora τ dessa janela
  foi prevista em τ − 48h ≤ **t − 24h**.
- A janela (t+24h, t+48h] usa a rodada de 3 dias antes, também prevista até **t − 24h**.
- A folga de 24h cobre o tempo de publicação de cada rodada.
- Um `assert` em `atributos_previsao` impede configurar uma rodada mais recente que isso.

**`teste_vazamento_previsao.py`:** altera, com valores aleatórios, todas as previsões que
ainda não tinham sido publicadas em t e confere que os atributos de t não mudam. Depois
altera uma previsão já publicada e confere que muda, para o teste não passar à toa.

---

## Passo 4 — Modelo (`train.py`): Random Forest calibrado com faixas de confiança

**O que foi feito:** um único `train.py` substitui o `train_mudancas.py` e o `train.py`
antigo.

**Candidatos comparados (todos calibrados da mesma forma):**

| Candidato | Papel |
|---|---|
| Regra de proximidade (média de 24h atual) | referência sem ML |
| Random Forest — janela completa / ponderada | **produto** (escolhe-se uma das duas) |
| Regressão logística — completa / ponderada | só comparação (o problema é linear?) |

**Protocolo (nenhuma escolha olha o teste):**

1. **Previsões fora da amostra (OOF):** validação walk-forward em 6 blocos na metade final
   do treino. Cada bloco é previsto por um modelo treinado só com o passado, com purga de
   168h.
2. **Calibração transferida:**
   - no bloco k, o calibrador (regressão isotônica) é ajustado nos blocos 1 a k−1;
   - o limiar de aviso (F1) é escolhido nos mesmos blocos;
   - o resultado é avaliado no bloco k.
3. **Seleção:** entre as janelas do Random Forest, vence o **menor Brier** médio desses
   blocos. O Brier mede a qualidade da probabilidade, que agora é o produto.
4. **Produto final:**
   - Random Forest treinado em todo o treino;
   - calibrador ajustado em todas as previsões OOF;
   - limiar de aviso.
5. **Teste, só para reportar:**
   - Brier e Brier skill (ganho sobre prever sempre a taxa média);
   - PR-AUC;
   - curva de confiabilidade;
   - avisos confirmados e avisos falsos por mês;
   - antecedência;
   - **tabela de faixas**.

**Índice de confiança:**

- Faixas fixadas **antes** de ver o teste: baixa (< 30%), média (30–60%), alta (≥ 60%).
- Para cada faixa, o teste mede:
  - **acerto**: % das horas da faixa em que o período crítico começou de fato em até 48h;
  - quantos inícios reais tiveram a faixa nas 48h anteriores.
- É esse acerto que a UBS vê ("quando dissemos ALTA, começou em X% das vezes").

**Saídas:**

| Arquivo | Conteúdo |
|---|---|
| `models/modelo_alerta.joblib` | modelo, calibrador, atributos, limiar de aviso, faixas com acerto (é o que o app vai ler) |
| `models/alerta_metadata.json` | métricas do teste do produto e da regra (vai para o Git) |
| `artifacts/comparativo.csv` | os 5 candidatos lado a lado |
| `artifacts/faixas_produto.csv` | tabela de faixas do produto |
| `artifacts/confiabilidade_teste.png` | curva de confiabilidade do produto e da regra |
| `artifacts/importancias_*.csv` | importância dos atributos (mostra se a previsão do tempo pesa) |
| MLflow | uma execução por candidato + `resumo_produto` |

**Critérios para dizer que o ML vale a pena** (definidos antes de rodar nos dados reais):

1. Brier skill > 0 e Brier menor que o da regra calibrada;
2. faixas bem separadas: "alta" acerta muito mais que "baixa";
3. avisos falsos por mês no máximo iguais aos da regra.

---

## Passo 5 — Orquestração (DVC) e teste de fumaça

**O que foi feito:**

- **`dvc.yaml` linear**, com 3 etapas:
  - `coletar`: os três `ingest*`;
  - `features`;
  - `treinar`: tem como métrica o `alerta_metadata.json`, então `dvc metrics diff`
    compara rodadas.

  Sem `foreach` de cenários e sem variáveis de ambiente.
- **`testes/teste_fumaca.py`:** gera dados brutos **sintéticos** com a mesma estrutura do
  ONS e do Open-Meteo, num mundo artificial em que o vento previsto antecipa o início. Em
  seguida roda `features.py`, o teste de vazamento e `train.py`, e confere que o modelo
  encontra o sinal. Tudo fica em `testes/tmp/`, que está fora do Git.

**Resultado do teste de fumaça (03/12/2026):**

| | Random Forest calibrado | Regra de proximidade calibrada |
|---|---|---|
| Brier (menor = melhor) | 0,04 | 0,22 |
| Brier skill | +0,83 | −0,04 |
| Avisos falsos/mês | 1,5 | 1,3 |

| Faixa | % das horas | Acerto |
|---|---|---|
| baixa | 64% | 1% |
| média | 8% | 29% |
| alta | 29% | 94% |

- O teste de vazamento passou e a previsão de vento ficou entre os atributos mais
  importantes.
- **Esses números não valem para os dados reais.** O mundo sintético foi construído para
  ter sinal; o teste só prova que o código funciona de ponta a ponta.

**Observação útil para o app:** na curva de confiabilidade, a faixa média foi otimista
(previu ~46% e aconteceu 29%). É por isso que o app deve mostrar à UBS o **acerto medido
da faixa**, e não a probabilidade bruta.

**Como rodar:** `uv run python testes/teste_fumaca.py`, que leva cerca de 1–2 min e não
precisa de internet.

---

## Passo 6 — Equipe e padrão de Git/GitHub

**Equipe:** Felipe, João, Juliano, Marina e Thirza. A divisão de tarefas por frente está na
planilha *Divisão de tarefas da equipe — V3*:

| Pessoa | Frente |
|---|---|
| Felipe | dados e coleta |
| João | modelo e avaliação |
| Juliano | app |
| Marina | qualidade e auditoria |
| Thirza | saúde, documentação e apresentação |

**O que foi feito:** o padrão de trabalho passou a ficar **dentro do repositório**, para que
quem clona já receba as mesmas regras.

| Arquivo | Para que serve |
|---|---|
| `CONTRIBUTING.md` | configuração da máquina, primeiro uso, fluxo de branches e PRs, mensagens de commit e o que o dono do repositório configura no GitHub |
| `.python-version` | todos usam o mesmo Python (3.12); o `uv` respeita sozinho |
| `.gitattributes` | fim de linha LF para todos, o que evita diffs gigantes entre Windows e macOS |
| `.editorconfig` | UTF-8, 4 espaços e sem espaços sobrando, em qualquer editor |
| `.pre-commit-config.yaml` | a cada commit roda o Ruff **do próprio projeto** (mesma versão da CI) e barra arquivos acima de 500 KB, conflitos de merge e chaves privadas |
| `.github/workflows/ci.yml` | em todo PR: `uv sync`, Ruff (lint e formatação) e o teste de fumaça completo |
| `.github/pull_request_template.md` | checklist do projeto em todo PR (Ruff, fumaça, nada de dados, `config.py`, teste não usado em escolhas, vazamento, passo a passo) |

- `pre-commit` entrou como dependência de desenvolvimento no `pyproject.toml`.
- **Fluxo combinado:**
  - `main` protegida;
  - uma branch por tarefa (`primeironome/assunto`);
  - pull request com 1 aprovação e CI passando;
  - integração por *squash and merge*.

**Ainda falta (no GitHub, pelo dono do repositório):**

- criar o repositório e convidar os 4 colaboradores;
- deixar só *squash merge*;
- ativar o ruleset da `main`.

A seção 7 do `CONTRIBUTING.md` traz o passo a passo. A CI não pôde ser testada aqui: a
primeira execução no GitHub confirma.

---

## Ajuste — `uv.lock` e DVC nas dependências (15/12/2026)

**Responsável:** Marina (qualidade).

**Problema:** o `uv.lock` não estava no repositório, e o DVC (usado no `dvc.yaml`) não estava
no `pyproject.toml`. Assim, cada pessoa podia instalar versões diferentes dos pacotes, e quem
fosse rodar `dvc repro` precisava instalar o DVC por fora.

**O que foi feito:**

- `uv add --dev dvc`: o DVC entrou no grupo `dev` do `pyproject.toml`;
- o `uv.lock` passou a ser versionado. Com ele, o `uv sync` instala as mesmas versões para
  todos, na CI também.
- `.pre-commit-config.yaml`: o `uv.lock` (cerca de 1 MB) foi liberado da checagem de arquivos
  acima de 500 KB, que bloqueava o commit dele; dados e modelos continuam barrados.

**Conferência:** teste de fumaça OK (Brier skill 0,83).

---

## Próximos passos

| # | Tarefa | Responsável | Situação |
|---|---|---|---|
| 7 | Primeira coleta real (`ingest_previsao.py`) e conferência das colunas da API | Felipe | pendente |
| 8 | `features.py` + `train.py` nos dados reais; comparar com os 3 critérios do Passo 4 | João | pendente |
| 9 | App: cartão com probabilidade, faixa e acerto histórico da faixa (ler `models/modelo_alerta.joblib`) | Juliano | pendente |
| 10 | Auditoria prospectiva diária (`auditoria/previsoes.csv`) | Marina | pendente |
| 11 | Confirmar a previsão do tempo com os mentores; atualizar `CONTEXTO_EQUIPE.md`, fluxograma e slides | Thirza | pendente |
