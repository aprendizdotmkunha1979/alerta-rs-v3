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

## Passo 7 — App lê `models/modelo_alerta.joblib` (tarefa 9, 04/12/2026)

**O que foi feito:**

- **O app lê o joblib direto.** `preparar_app.py` e a pasta `app_data/` saíram: o
  `app_logica.py` abre o pacote do `train.py`, aplica o Random Forest e o calibrador às
  horas de teste e às recentes e monta a linha do tempo. O Streamlit guarda o resultado em
  cache e recalcula sozinho quando o joblib ou os CSVs mudam.
- **Cartão novo para a UBS:** nível (crítico / alerta de início em até 48h / sem alerta) +
  **índice de confiança** (baixa / média / alta) + **acerto medido da faixa no teste**, em
  vez da probabilidade bruta como número principal.
- **Páginas:** Previsão atual, Simulação, Linha do tempo (com a probabilidade hora a hora),
  Auditoria (com acerto por faixa daqui para a frente) e Sobre o modelo (faixas, RF × regra
  de proximidade, critérios do Passo 4, curva de confiabilidade, importâncias e limitações).
  O plano do ONS e o pré-alerta de 48h por regra saíram da tela.
- **`calibracao.py` (novo):** o `Calibrador` e `faixa_de` saíram do `train.py`. Motivo: o
  `train.py` roda como script, e uma classe definida nele vai para o joblib como
  `__main__.Calibrador`, que o app não consegue abrir. O app ainda abre joblibs antigos.
- **`registrar_previsao.py` (novo, substitui o `preparar_app.py`):** confere modelo × dados ×
  `alerta_metadata.json` e grava a previsão atual em `auditoria/previsoes.csv` (colunas
  novas: probabilidade, faixa, limiar de aviso, previsão do tempo disponível).
- **Conferência com o treino:** o app recalcula o Brier do teste com o joblib e o dataset
  atuais e compara com o `alerta_metadata.json` (e o nome do modelo e o limiar em MWmed).
  Se não bater, avisa em todas as páginas e o `registrar_previsao.py` para.
- **Teste de fumaça:** ganhou a etapa 4, que abre o joblib como o app e exige o mesmo Brier.
  Resultado em 04/12: Brier skill +0,83, 5.050 horas no app (48 recentes), conferência ok.
  O `train.py` também foi rodado como script e o joblib aberto em outro processo.
- `pyproject.toml`: `calibracao` em `known-first-party`.

**Não testado aqui:** a renderização no navegador (o Streamlit não estava instalado no
ambiente). As cinco páginas foram executadas com um Streamlit simulado, o que pega erros de
dados e de lógica, mas não de layout. **Juliano:** abrir com `uv run streamlit run app.py`
e conferir visualmente.

**Observação para o João:** o `train.py` conta os inícios do teste pelo estado **conhecido**
(com 48h de atraso), enquanto o alvo usa o estado real. Isso empurra os eventos 48h para a
frente e pode inflar avisos confirmados e antecedência na tabela do teste (no fumaça, a
antecedência mediana deu exatamente 48h). Brier e faixas não são afetados. A Linha do tempo
do app usa o estado real. *(Corrigido no Passo 8.)*

---

## Passo 8 — Revisão do código e contagem de avisos pelo estado real (11/12/2026)

**Correção principal (`features.py`, `train.py`, `config.py`):**

- O `features.py` grava uma coluna nova, `estado_critico_real`: o estado na hora t pela
  média de 24h **sem** o atraso do ONS.
- A coluna está em `COLUNAS_FORA_DO_MODELO` (na hora t ela ainda não foi publicada; usá-la
  como atributo seria vazamento). Há `assert` no `features.py` e no `train.py`.
- `train.eventos_de_inicio` conta os inícios do teste por essa coluna. Antes contava pelo
  estado conhecido, e cada evento aparecia exatamente 48h depois do início de verdade.
- Métrica nova no teste: `positivos_ja_criticos_pct`, a fração das horas calmas com alvo 1
  em que o período **já tinha começado de verdade** (o ONS ainda não tinha publicado).
- O `train.py` recusa um dataset sem `estado_critico_real` e pede para rodar o
  `features.py` de novo.

**Teste de fumaça (11/12):** passou. Ganhou duas conferências: os eventos do `train.py` são
os do estado real (deslocados 48h em relação aos do estado conhecido) e o estado real não
aparece entre os atributos.

| | Antes (estado conhecido) | Depois (estado real) |
|---|---|---|
| Inícios no teste | 14 | 14 (os mesmos, 48h antes) |
| Avisos confirmados (RF) | 14/24 | 14/24 |
| Faixa baixa antes de um início | 7 de 14 | 3 de 14 |
| Faixa média antes de um início | 9 de 14 | 12 de 14 |
| Horas calmas com alvo 1 já críticas de verdade | — | 44% |

No sintético os avisos não mudaram porque o modelo fica em alerta por muitas horas seguidas;
nos dados reais a diferença pode aparecer. A antecedência mediana continua 48h no sintético
porque a métrica tem esse teto (mede até 48h antes do início) e o modelo avisa cedo.

**App (`app.py`):** a legenda da Linha do tempo agora explica que o `train.py` é mais rígido
(só confirma o aviso se o período começou depois do início do aviso) e o botão "Próximo aviso"
usa `AGRUPAR_AVISOS_H` do `config.py` em vez de 12 fixo. As cinco páginas foram abertas no
testador do Streamlit (`streamlit.testing`) com os dados do fumaça: nenhuma exceção, e os
botões da Simulação funcionam. O layout ainda precisa ser visto no navegador.

**Revisão do código (achados sem correção, para a equipe decidir):**

| Achado | Onde | Sugestão |
|---|---|---|
| O alvo mistura antecipação com atraso de publicação (44% no fumaça) | `features.calcular_estado_e_alvo` | Apresentar como "período crítico em curso ou começando em até 48h"; ou, numa V3.1, treinar só nas horas em que o estado real também é calmo |
| Calibrador ajustado em previsões de modelos com menos dados que o modelo final | `train.executar` | Conferir a curva de confiabilidade nos dados reais; se ficar fora da diagonal, testar `sigmoide` decidindo pelo `cv_brier` |
| Colunas constantes são removidas olhando o período inteiro, incluindo o teste | `features.executar_pipeline` | Efeito desprezível; para ser rigoroso, decidir só com o treino |
| Séries diárias do ONS com +1 dia e mais 48h de atraso (efetivo ~72h) | `features.construir_features` | Conservador, sem vazamento; conferir se é o atraso real da carga/EAR/ENA |
| `python-dateutil` usado no `features.py` sem estar no `pyproject.toml` | `pyproject.toml` | Adicionado como dependência explícita |
| `pd.Timestamp.now()` usa o fuso do servidor | `app.painel` | Rodando no Streamlit Cloud (UTC), o aviso de dados atrasados erra 3h |
| `ingest_previsao.py` pede `end_date` 2 dias no futuro | `ingest_previsao.baixar_polo` | Conferir na primeira coleta real (tarefa 7) |

---

## Passo 9 — Primeira rodada real e mitigações (11/12/2026)

### 9a. Coleta e primeira rodada nos dados reais (tarefas 7 e 8)

- Os dados brutos do ONS e do clima foram copiados da V2.4 (com `cp -Rp`, para manter as
  datas) e atualizados com `ingest.py` e `ingest_clima_hidro.py`.
- `ingest_previsao.py` estourava o tempo da API pedindo um ano por vez. Passou a baixar
  **mês a mês**, com retentativas e retomada (meses fechados ficam em
  `data/raw/previsao_clima_rs/blocos/`). Coleta completa nos 4 polos; vento a 100 m
  preenchido; `teste_vazamento_previsao.py`: sem vazamento.
- `features.py`: 33.795 horas, 74 atributos, limiar 632,8 MWmed, 72% das horas com previsão
  do tempo. Horas calmas com início em 48h: 15,8% no treino e 25,0% no teste.

**Resultado no teste (04/03 a 07/12/2026, 18 inícios reais, atraso de 48h, isotônica):**

| | Random Forest (selecionado) | Regra de proximidade |
|---|---|---|
| Brier (menor = melhor) | 0,144 (skill +0,23) | **0,120** (skill +0,36) |
| PR-AUC | 0,69 | 0,68 |
| Avisos confirmados | 10/41 (24%) | 9/29 (31%) |
| Avisos falsos/mês | 3,4 | **2,2** |
| Antecedência mediana | 27h | 29,5h |

| Faixa | % das horas | Acerto | Inícios com a faixa nas 48h antes |
|---|---|---|---|
| baixa | 48% | 10% | 4 de 18 |
| média | 30% | 11% | 6 de 18 |
| alta | 22% | 77% | 8 de 18 |

- **Nenhum dos três critérios passou.** Na validação o Random Forest venceu a regra por
  pouco (Brier 0,196 × 0,201); no teste, a regra foi melhor.
- **64% das horas calmas com alvo 1 já estavam críticas de verdade.** O acerto da faixa alta
  vem principalmente de períodos que já tinham começado sem o ONS publicar.
- A faixa média ficou mal calibrada (prevê 43%, acontece 11%).
- Com a contagem antiga (estado conhecido), os avisos confirmados davam 41% (RF) e 59%
  (regra): a correção do Passo 8 mudou bastante o retrato.
- A regressão logística teve 10/21 avisos confirmados e 1,2 falso/mês, mas Brier pior
  (0,182). Não foi escolhida: trocar agora seria escolher olhando o teste.

### 9b. Mitigações (decididas depois de ver o teste)

Atenção: estas mudanças vieram **depois** de ver o teste de 9a. Para não escolher olhando o
teste, cada escolha é feita pela validação dentro do treino ou por um fato medido nas
fontes. A avaliação limpa daqui para a frente é a **auditoria diária**.

| Mudança | Arquivo | Como foi decidida |
|---|---|---|
| Atraso do ONS de 48h para **36h** | `config.py` | Fato medido: 36h em 02/12 e 35h em 11/12 |
| Aviso quando o atraso real passa de `LATENCIA_H` | `features.py` | Proteção: a previsão atual pararia antes de agora |
| Calibração **isotônica ou sigmoide**, por candidato | `train.py`, `config.py` | Menor Brier médio na validação walk-forward |
| **Intervalos de 90%** no teste (blocos de 7 dias) e Wilson para avisos confirmados | `train.py` | Só para reportar: não mudam nenhuma escolha |
| Rótulos legíveis para ENA, EAR, carga e clima no app | `app_logica.py`, `app.py` | Interface |
| App mostra o método de calibração e os intervalos | `app.py` | Interface |

**Teste de fumaça (11/12):** passou com as mudanças; as cinco páginas do app abriram sem
erro no testador do Streamlit. No sintético a sigmoide empatou com a isotônica na validação
(0,058) e foi escolhida.

### 9c. Segunda rodada real (11/12/2026, com o 9b)

Atraso de 36h; a validação escolheu a calibração **sigmoide** para o Random Forest completo
(CV Brier 0,165 contra 0,179 da isotônica). Mesmo teste: 04/03 a 07/12/2026, 18 inícios.

| | Random Forest | Regra de proximidade | Intervalo de 90% |
|---|---|---|---|
| Brier | 0,122 (skill +0,32) | **0,100** (skill +0,42) | RF 0,086–0,159; regra 0,064–0,151 |
| RF − regra (Brier) | | | −0,005 a +0,040; RF melhor em 10% dos sorteios |
| PR-AUC | 0,74 | 0,77 | |
| Avisos confirmados | 10/41 (24%) | 9/29 (31%) | RF 15–37%; regra 19–46% |
| Avisos falsos/mês | 3,4 | **2,2** | |
| Antecedência mediana | 36,5h | 39h | |

| Faixa | % das horas | Acerto | Intervalo de 90% | Inícios com a faixa nas 48h antes |
|---|---|---|---|---|
| baixa | 59% | 8% | 2–17% | 5 de 18 |
| média | 21% | 14% | 5–32% | 5 de 18 |
| alta | 21% | 76% | 63–89% | 9 de 18 |

**Leitura:**

- **Atraso menor melhorou os dois:** Brier do RF de 0,144 para 0,122 e da regra de 0,120 para
  0,100. Menos atraso nos dados ajuda mais que trocar de modelo.
- **O modelo continua sem superar a regra.** Os intervalos se cruzam, mas o RF só foi melhor
  em 10% dos sorteios. Critérios 1 e 3: não passam.
- **Critério 2 passa para alta × baixa:** os intervalos não se cruzam (63–89% × 2–17%). A
  faixa média continua parecida com a baixa.
- 58% das horas calmas com alvo 1 já estavam críticas de verdade (era 64% com 48h).
- Avisos confirmados e falsos/mês saíram iguais aos da 1ª rodada nos dois métodos, embora a
  antecedência tenha mudado. Vale conferir no `artifacts/comparativo.csv` se o limiar de
  aviso também ficou igual; se for coincidência, os avisos são agrupados em episódios longos.

**Conclusão para a apresentação:** com os dados abertos do ONS atrasados, a regra simples é
tão boa ou melhor que o Random Forest; o ganho veio de reduzir o atraso. **O gargalo é o
acesso aos dados, não o modelo.** A faixa ALTA é um índice útil (76% de acerto, intervalo
63–89%), mas a regra também usa a média de 24h, que é a informação que mais pesa.

---

## Passo 10 — Alerta focado em Candiota (11/12/2026)

### 10a. Diagnóstico por polo (`diagnostico_polos.py`)

| Polo | Usinas | Média | Desligado | Inícios treino / teste |
|---|---|---|---|---|
| Candiota | Candiota III e Pampa Sul (carvão) | 424,5 MW | 11% | 64 / 18 |
| Canoas | UTE Canoas (**óleo diesel**, não gás) | 7,8 MW | 96% | 20 / 15 (são acionamentos: limiar = 0) |
| Uruguaiana | UTE Uruguaiana (gás) | 0,9 MW | 99,5% | 14 / 17 (idem) |
| Outros | PQU RSRS TERM, CMPC, CGVE Innova (industriais) | 18,4 MW | 0,1% | 54 / 3 |
| RS inteiro (alvo até aqui) | todas | 451,6 MW | 0% | 63 / 20 |

- **Candiota é 94% da geração fóssil do RS.** O alerta "do RS" já era, na prática, de Candiota.
- Em Canoas e Uruguaiana o percentil 75 é zero: um "período crítico" ali seria só a usina
  ligar. É outra pergunta (modelo de acionamento), com poucos eventos.
- O ONS usa duas grafias para as mesmas usinas ("CANDIOTA III" e "Candiota III").

### 10b. Decisão: o alerta passa a ser só de Candiota

**Motivo:** escopo, não resultado. O alerta precisa ser verdadeiro sobre o que cobre; dizer
"RS" sugeria proteção às UBSs de Canoas que o sistema não dá. É mais uma decisão posterior ao
teste: a avaliação limpa continua sendo a auditoria.

| Mudança | Arquivo |
|---|---|
| `USINAS_ALVO = ("CANDIOTA", "PAMPA SUL")`: o alvo soma só essas usinas (as duas grafias) | `config.py`, `features.py` |
| Coluna do alvo renomeada: `rs_termica_fossil_mw` → `candiota_termica_mw` | todos |
| Clima observado só de Candiota (`POLOS_CLIMA`), lido pelo nome do arquivo | `config.py`, `features.py` |
| Previsão do tempo: Canoas saiu de `POLOS_PREVISAO`; um `previsao_canoas.csv` antigo é ignorado | `config.py`, `features.py` |
| `cleaning_history.json` lista as usinas do alvo e as que ficaram de fora | `features.py` |
| Textos do app: "Geração Candiota", limitação "só Candiota" | `app.py`, `app_logica.py` |
| Polo eólico do teste de fumaça com o nome real (`santa_vitoria_do_palmar`) | `testes/teste_fumaca.py` |

As colunas de clima mantêm o prefixo `rs_` (ex.: `rs_temp_media_c`), agora só com Candiota.
O vento previsto nos parques eólicos continua: afeta o sistema todo.

**Teste de fumaça (11/12):** passou; limiar sintético 449 MW (só a usina de Candiota do mundo
artificial); cinco páginas do app sem erro.

**Para rodar nos dados reais:** `features.py` e `train.py` de novo. Renomear o
`auditoria/previsoes.csv` (ex.: `previsoes_rs_inteiro.csv`): a previsão de 11/12 foi feita
com o alvo antigo e não é comparável.

### 10c. Terceira rodada real: só Candiota (11/12/2026)

Atraso de 36h. Selecionado na validação: **Random Forest ponderado, calibração sigmoide**
(CV Brier 0,241 contra 0,299 da isotônica). Teste com 16 inícios reais.

| | Random Forest | Regra de proximidade | Intervalo de 90% |
|---|---|---|---|
| Brier | 0,108 (skill +0,33) | 0,11 (skill +0,35) | RF 0,071–0,150; regra 0,067–0,150 |
| RF − regra (Brier) | | | −0,008 a +0,013; RF melhor em 33% dos sorteios |
| PR-AUC | 0,70 | 0,68 | |
| Avisos confirmados | 6/35 (17%) | 5/21 (24%) | RF 9–30%; regra 12–41% |
| Avisos falsos/mês | 3,2 | **1,8** | |
| Antecedência mediana | 33h | 35h | |

| Faixa | % das horas | Acerto | Intervalo de 90% | Inícios com a faixa nas 48h antes |
|---|---|---|---|---|
| baixa | 83% | 9% | 4–16% | 5 de 16 |
| média | 10% | 71% | 50–84% | 5 de 16 |
| alta | 7% | 89% | 70–100% | 4 de 16 |

**Leitura:**

- **Brier: empate técnico com a regra** (RF melhor em 33% dos sorteios). Critério 1 não passa.
- **Avisos falsos: a regra continua melhor** (1,8 × 3,2 por mês). Critério 3 não passa.
- **Critério 2 passa com folga:** baixa 9% (4–16%) contra média 71% (50–84%) e alta 89%
  (70–100%). Pela primeira vez a faixa média se separa da baixa. Na prática o índice é
  "baixa" (83% das horas) contra "média ou alta" (17% das horas, acerto de 70–90%).
- **Mas antecipa pouco:** só 9 dos 16 inícios tiveram média ou alta nas 48h anteriores, e 55%
  das horas calmas com alvo 1 já estavam críticas de verdade.
- **Sinal de alerta na validação:** o CV Brier do RF (0,241 e 0,260) ficou **acima** da
  referência de prever sempre a taxa média (0,234). Na validação, o modelo foi pior que um
  palpite constante; no teste foi melhor. Isso indica instabilidade entre períodos (mudança de
  regime), não um modelo confiável. Vale dizer isso na apresentação.
- Falta comparar com as **faixas da regra** (`proximidade_faixas_teste` no
  `alerta_metadata.json`): se a regra também separar bem as faixas, o índice de confiança
  não depende do ML.

---

## Passo 11 — Produto: regressão logística enxuta (11/12/2026)

**Por quê:** na 3ª rodada (Passo 10c), o Random Forest com 74 atributos empatou com a regra
de uma variável, e na validação ficou pior que prever a taxa média: com ~16 inícios no teste,
muitos atributos levam a padrões que não se repetem. A equipe escolheu um meio-termo simples e
estável.

**O produto:** regressão logística com **5 variáveis fixadas no `config.py` antes de rodar**,
pelo conhecimento do problema (não pelo teste):

| Variável | Por que entra |
|---|---|
| `candiota_termica_mw_media_24h` | quão perto do limiar está a geração recente (é a regra) |
| `candiota_termica_mw_media_24h_delta_24h` | tendência: a média está subindo ou descendo |
| `horas_no_estado_atual` | há quanto tempo está calmo |
| `sul_cmo_r_mwh` | preço da energia no Sul: sistema apertado aciona térmicas |
| ENA bruta do Sul (`sul_ena_*`, a coluna com "bruta") | pouca chuva nos rios exige mais térmica |

- Sem `class_weight`: a calibração transforma o escore em probabilidade depois.
- A validação escolhe só a janela (completa ou ponderada) e a calibração (isotônica ou
  sigmoide). Random Forest, regressão logística completa e regra seguem no comparativo.
- O `train.py` grava `artifacts/coeficientes_*.csv`; o app mostra os coeficientes
  padronizados (positivo aumenta o risco) em *Sobre o modelo* e "previsão do tempo: não
  usada" no painel.
- Teste de fumaça: passou. Como o sinal sintético está só no vento previsto, ali a logística
  enxuta empata com a regra; o teste confere que o produto usa só as 5 variáveis e que o
  Random Forest do comparativo ainda acha o sinal.

**Atenção:** é mais uma escolha feita depois de ver o teste (Passos 9a a 10c). O resultado
da 4ª rodada vale como descrição; a avaliação limpa é a auditoria diária.

### 11a. Quarta rodada real (11/12/2026): a logística enxuta foi pior

Selecionada na validação: janela completa, calibração sigmoide (CV Brier 0,263; a referência
de prever sempre a taxa média é 0,234). Teste com 16 inícios.

| | Logística enxuta | Regra (média de 24h) | Intervalo de 90% |
|---|---|---|---|
| Brier | 0,142 (skill +0,15) | **0,11** (skill +0,35) | produto − regra: +0,013 a +0,054; produto melhor em **0%** dos sorteios |
| PR-AUC | 0,46 | **0,68** | |
| Avisos confirmados | 11/54 (20%) | 5/21 (24%) | |
| Avisos falsos/mês | 4,8 | **1,8** | |
| Faixa baixa / média / alta | 13% / 43% / 61% | 10% / 59% / 90% | |

**Leitura:** somar CMO, ENA, tendência e horas no estado à média de 24h **piorou** o
resultado, e já na validação o modelo foi pior que um palpite constante. Hipóteses: CMO e ENA
mudaram de patamar com o novo regime de 2024 (o modelo linear extrapola mal); as horas no
estado crescem sem limite em períodos calmos longos; e a relação com a média de 24h não é
linear, o que a calibração da regra captura e a logística não. Conclusão: entre todos os
modelos testados, **o melhor é o mais simples, a média de 24h calibrada**.

---

## Passo 12 — O produto é o candidato de menor Brier na validação (11/12/2026)

**Validação walk-forward da 4ª rodada (só treino):**

| Candidato | Calibração | CV Brier |
|---|---|---|
| **proximidade (média de 24h calibrada)** | sigmoide | **0,200** |
| random_forest__ponderado | sigmoide | 0,241 |
| random_forest__completo | sigmoide | 0,260 |
| logistica_enxuta__completo | sigmoide | 0,263 |
| logistica_enxuta__ponderado | sigmoide | 0,289 |
| regressao_logistica__completo | isotônica | 0,331 |
| regressao_logistica__ponderado | isotônica | 0,336 |
| *referência: prever sempre a taxa média* | | *0,234* |

A regra foi a melhor na validação e a **única** melhor que a referência. A escolha do produto
fica justificada só com o treino, sem olhar o teste.

**Mudança no critério:** o `train.py` deixou de fixar o tipo de modelo do produto. **O produto
é o candidato de menor Brier na validação, entre todos** (regra incluída). Hoje, a regra; se
dados melhores fizerem outro modelo ganhar, ele vira o produto sem mudar o código.

| Mudança | Arquivo |
|---|---|
| `RegraProximidade` (modelo de uma variável) e `escore_modelo`, importáveis pelo joblib | `calibracao.py` |
| Seleção entre todos os candidatos; a comparação é a regra ou, se o produto for a regra, o melhor dos outros na validação | `train.py` |
| `alerta_metadata.json` ganha `comparacao_nome`, `comparacao_teste` e `comparacao_faixas_teste` | `train.py` |
| App prevê com qualquer modelo; *Sobre o modelo* explica a escolha e compara com o melhor modelo complexo | `app_logica.py`, `app.py` |
| Fumaça confere a seleção pelo menor CV Brier e o caminho "regra como produto" (joblib + previsão) | `testes/teste_fumaca.py` |

**Para a apresentação:** testamos três níveis de complexidade com o mesmo protocolo. Venceu o
mais simples: com os dados abertos do ONS atrasados, a informação útil está na geração
recente de Candiota. É ML mínimo (uma variável, calibração ajustada aos dados e escolhida pela
validação), mais estável e mais fácil de explicar à UBS.

### 12a. Quinta rodada real (11/12/2026): produto final da V3

Selecionado sem olhar o teste: **proximidade (média de 24h), calibração sigmoide** (CV Brier
0,200; isotônica 0,203). Comparação: Random Forest ponderado. Teste com 16 inícios.

| | Produto (média de 24h calibrada) | Random Forest ponderado | Intervalo de 90% |
|---|---|---|---|
| Brier | 0,11 (skill +0,35) | 0,11 (skill +0,33) | produto melhor em 67% dos sorteios |
| PR-AUC | 0,68 | 0,70 | |
| Avisos confirmados | 5/21 (24%) | 6/35 (17%) | produto 12–41%; RF 9–30% |
| Avisos falsos/mês | **1,8** | 3,2 | |
| Antecedência mediana | 35h | 33h | |

| Faixa | % das horas | Acerto | Intervalo de 90% |
|---|---|---|---|
| baixa | 84% | 10% | 4–17% |
| média | 7% | 59% | 35–78% |
| alta | 9% | 90% | 80–96% |

Contra o melhor modelo complexo, os três critérios ficam a favor do produto: Brier igual ou
melhor, faixas bem separadas e quase metade dos avisos falsos. Ressalvas que continuam: poucos
eventos (16), 55% dos acertos são períodos já iniciados sem o ONS publicar, e várias decisões
foram tomadas depois de ver o teste. A avaliação limpa é a auditoria diária a partir daqui.

---

## Passo 13 — Foco na concentração de poluentes: camada de dispersão prevista (14/12/2026)

**Por quê:** o foco do aplicativo é avisar a UBS sobre a **possibilidade de concentração de
poluentes perto do solo**. O despacho de Candiota é condição necessária, mas não suficiente:
a mesma geração pode se dispersar ou ficar presa perto do chão, e isso depende da atmosfera.
É aí que entra a previsão do tempo. No Passo 12 ela não ajudou a prever o **despacho**, e
isso faz sentido, porque uma noite de inversão térmica não faz a usina gerar mais. O papel
dela é prever a **dispersão**.

**Risco de concentração = despacho × dispersão** (o que a UBS vê primeiro no app):

| Despacho (modelo) | Dispersão prevista (48h) | Risco de concentração |
|---|---|---|
| Período crítico ou alerta de início | Desfavorável | **Alto** |
| Período crítico ou alerta de início | Favorável ou sem previsão | **Moderado** |
| Sem período crítico nem alerta | qualquer | **Baixo** (a dispersão aparece como informação) |

**Dispersão prevista:**

- Mesma regra do índice com o clima observado (`rs_indice_inversao_termica`), agora com a
  **previsão já emitida** para Candiota: 1 ponto para vento a 10 m < 9 km/h, 1 para
  amplitude térmica de 24h > 10 °C e 1 para noite (20h–08h).
- **Hora desfavorável:** índice = 3, ou seja, as três condições juntas (noite calma e de céu
  limpo, a assinatura da inversão radiativa). Com "≥ 2", qualquer noite de céu limpo
  contaria, mesmo com vento forte misturando o ar. No teste de fumaça isso deixou a camada
  ligada em 100% das horas.
- **Dispersão desfavorável:** pelo menos 6 horas desfavoráveis nas próximas 24h ou entre 24h
  e 48h.
- Os dois valores (`INDICE_DISPERSAO_DESFAVORAVEL = 3`, `HORAS_DESFAVORAVEIS_ALERTA = 6`) estão
  no `config.py` e foram fixados pelo conhecimento do problema, sem olhar nenhum resultado.
- **Anti-vazamento:** a mesma regra dos outros atributos de previsão (rodada de 2 dias antes
  para 0–24h e de 3 dias antes para 24–48h, as duas publicadas até t − 24h). A amplitude
  olha só para trás. O `teste_vazamento_previsao.py` passou a cobrir essas colunas sem
  nenhuma mudança, porque elas saem de `atributos_previsao`.
- **Não é atributo do modelo de despacho:** as colunas `disp_prev_*` estão em
  `COLUNAS_FORA_DO_MODELO`, e há `assert` no `features.py` e conferência no teste de fumaça.
  O modelo de despacho e a seleção do Passo 12 ficam exatamente como estavam.
- **Conferência sem olhar o alvo:** o `features.py` compara o índice previsto com o observado
  na mesma hora (concordância, sensibilidade e precisão das horas desfavoráveis) e grava o
  resultado em `cleaning_history.json` (`dispersao_prevista_vs_observada`). O app mostra isso
  em *Sobre o modelo*.

| Mudança | Arquivo |
|---|---|
| `wind_speed_10m` em `VARIAVEIS_PREVISAO`; parâmetros da camada de dispersão; `disp_prev_*` fora do modelo | `config.py` |
| Baixa de novo os blocos mensais salvos sem alguma variável pedida (ex.: `wind_speed_10m`) | `ingest_previsao.py` |
| `indice_dispersao` (mesma regra para observado e previsto), `indice_dispersao_previsto`, colunas `disp_prev_horas_*` e `disp_prev_max_*`, `concordancia_dispersao`, `resumir_dispersao` | `features.py` |
| `classificar_dispersao`, `nivel_exposicao`, níveis de risco com ações para a UBS, `texto_dispersao`; auditoria com 4 colunas novas (um arquivo antigo ganha as colunas sem perder linhas) | `app_logica.py` |
| Cartão principal = risco de concentração + dispersão prevista; o despacho vai para um cartão secundário; faixa colorida de risco nos gráficos; seção *Camada de dispersão* e limitações novas em *Sobre o modelo*; risco e dispersão na *Auditoria* | `app.py` |
| Registra risco, dispersão e horas desfavoráveis | `registrar_previsao.py` |
| Dados sintéticos com vento a 10 m e amplitude variável; conferências novas (dispersão no dataset e fora do modelo, regra do risco, migração da auditoria) | `testes/teste_fumaca.py` |

**Teste de fumaça (14/12):** passou, em cerca de 2 minutos.

- Sem vazamento, inclusive na dispersão.
- Random Forest do comparativo com skill +0,78; nenhuma coluna `disp_prev_*` entre os
  atributos.
- No mundo sintético, dispersão desfavorável em 58% das horas com previsão. Risco nas horas
  do app: baixo 58%, alto 25%, moderado 18%.
- O `registrar_previsao.py` migrou um `previsoes.csv` antigo e registrou a previsão nova.
- As cinco páginas abriram sem erro no testador do Streamlit.
- Ruff sem apontamentos.
- Os números do mundo sintético não valem para os dados reais.

**Opção B avaliada: usar a concentração de poluentes como alvo (14/12).** Por enquanto não é
viável:

- Para o Brasil, a API de qualidade do ar do Open-Meteo usa o **CAMS global, com ~45 km de
  resolução**. Ela não tem o arquivo de "previsões já emitidas" que a previsão do tempo tem,
  então não dá para treinar com a previsão como era conhecida na época.
- O CAMS usa um **inventário de emissões com médias mensais**. A concentração dele perto de
  Candiota não responde ao despacho real hora a hora; responde ao inventário e à
  meteorologia. Um modelo treinado nisso aprenderia de novo a dispersão, não a usina.
- **Medição local:** há estações automáticas de SO₂ em Candiota, com dados em relatórios de
  monitoramento publicados no site do IBAMA (PDF, não API). Elas servem para uma
  **validação externa manual** da camada de dispersão: os dias de risco alto tiveram SO₂ mais
  alto? Não servem como alvo de treino agora.

**Para rodar nos dados reais:**

```bash
uv run python ingest_previsao.py            # baixa de novo os meses sem wind_speed_10m
uv run python teste_vazamento_previsao.py
uv run python features.py                   # imprime % de dispersão desfavorável e a concordância
uv run python train.py
uv run python registrar_previsao.py
```

**A conferir na 1ª rodada real:**

- se `wind_speed_10m_previous_day3` veio preenchido;
- a % de horas com dispersão desfavorável impressa pelo `features.py`: se ficar acima de ~60%
  ou abaixo de ~5%, a camada não discrimina. Nesse caso, rever os dois parâmetros **sem olhar
  o teste** e registrar aqui;
- a concordância previsto × observado (`dispersao_prevista_vs_observada`).

**Para a apresentação:** "O modelo prevê **quando** a usina vai gerar; a previsão do tempo diz
**se essa geração vai ficar no ar que as pessoas respiram**." O ML continua no despacho
(probabilidade calibrada e faixas). A camada de dispersão é uma regra física simples e
transparente, e a equipe deve dizer isso com clareza.

### 13a. Sexta rodada real (14/12/2026): camada de dispersão nos dados reais

**Coleta e dataset:**

- `ingest_previsao.py` baixou de novo os 36 meses dos 3 polos, agora com `wind_speed_10m`.
  `teste_vazamento_previsao.py`: sem vazamento.
- `features.py`:
  - 33.996 horas e 76 atributos (os 2 novos são o vento a 10 m previsto em Candiota, para
    0–24h e 24–48h);
  - limiar de 608,0 MWmed;
  - 72,4% das horas com previsão do tempo;
  - horas calmas com início em 48h: 14,96% no treino e 20,75% no teste.
- O `features.py` avisou que os dados do ONS estavam **106h atrasados** (último dado de
  11/12). Rodar `ingest.py` e `ingest_clima_hidro.py` antes da próxima rodada; sem isso, a
  previsão atual do app para em 11/12 10h.

**Camada de dispersão:**

| Medida | Valor |
|---|---|
| Horas com dispersão prevista desfavorável | **37,6%** (32,6% nas horas de período crítico) |
| Previsto × observado (hora desfavorável): concordância | 89,1% |
| Sensibilidade (horas desfavoráveis observadas que a previsão pegou) | 65,1% |
| Precisão (horas marcadas que foram desfavoráveis de fato) | 36,6% |

- Os 37,6% estão dentro da faixa combinada (5–60%), então os parâmetros foram mantidos.
- A camada erra para o lado da cautela: pega 2 de cada 3 horas desfavoráveis, mas só ~1 em 3
  das horas marcadas se confirma. Para um aviso preventivo de saúde, isso é aceitável.
- O "observado" é a reanálise do Open-Meteo, não uma estação, então também tem erro.
- Dispersão ruim e período crítico quase não coincidem (32,6% × 37,6%). A camada traz
  informação que o despacho não tem.

**Treino:** selecionado sem olhar o teste: **proximidade (média de 24h), calibração sigmoide**
(CV Brier 0,198; isotônica 0,200). A comparação foi a logística enxuta ponderada, com CV
Brier de 0,199: quase empate na validação. Teste com 15 inícios reais.

| | Produto (média de 24h calibrada) | Logística enxuta ponderada | Intervalo de 90% |
|---|---|---|---|
| Brier | **0,11** (skill +0,34) | 0,14 (skill +0,11) | produto 0,065–0,150; comparação 0,092–0,191; produto melhor em **100%** dos sorteios |
| PR-AUC | **0,67** | 0,43 | |
| Avisos confirmados | 5/21 (24%) | 11/58 (19%) | produto 12–41%; comparação 12–29% |
| Avisos falsos/mês | **1,77** | 5,20 | |
| Antecedência mediana | 35h | 34h | |

| Faixa | % das horas | Acerto | Intervalo de 90% | Inícios com a faixa nas 48h antes |
|---|---|---|---|---|
| baixa | 85% | 10% | 4–17% | 5 de 15 |
| média | 6% | 56% | 32–76% | 2 de 15 |
| alta | 9% | 90% | 79–95% | 6 de 15 |

**Leitura:**

- O resultado é praticamente igual ao da 5ª rodada (12a): mesmo produto, Brier 0,11 e faixas
  baixa 10% / média 56% / alta 90%.
- Os 2 atributos novos (vento a 10 m previsto) não mudaram a escolha.
- 57% das horas calmas com alvo 1 já estavam críticas de verdade (era 55%): o alerta de
  despacho continua confirmando mais do que antecipando.
- O produto do despacho fica congelado. O ganho do Passo 13 está na mensagem à UBS (risco de
  concentração), não no Brier.

---

## Passo 14 — Interface nova e página do celular para as UBSs (14/12/2026)

**Interface do painel (Streamlit):**

- A tela inicial virou uma equação: **Usinas de Candiota × Atmosfera = Risco**.
- Paleta própria: verde, ocre e vermelho para o risco; índigo para a atmosfera, para que o
  vermelho apareça só quando o risco é alto.
- Fonte Atkinson Hyperlegible e tema em `.streamlit/config.toml`.
- O caso "risco baixo com dispersão ruim" ganhou um texto e uma ação próprios.
- Corrigido um erro: a faixa de risco hora a hora aparecia vazia (a altura do gráfico no
  Streamlit inclui a legenda, e o zoom recortava as barras).

**Página do celular (PWA):** é para quem age na UBS; o painel fica para quem analisa.

- `gerar_pwa.py` gera `site/` com uma página de uma tela só: risco, porquê, o que fazer,
  confiança e os últimos 7 dias.
- A página é instalável no celular, funciona sem internet com a última previsão salva e
  avisa quando a previsão está velha (mais de 24h) ou vencida (passou das 48h).
- Os textos vêm de `app_logica.termos_equacao`, a mesma função do painel.
- O `registrar_previsao.py` gera a página todo dia, e o workflow
  `.github/workflows/pages.yml` publica no GitHub Pages.
- Guia de publicação e instalação: `PWA.md`.

**Testes:**

- Teste de fumaça passou, com uma etapa nova que confere que a página do celular diz o
  mesmo que o painel.
- Cinco páginas do painel sem erro.
- No celular simulado, a página abriu com previsão recente e com previsão vencida, e
  funcionou sem internet.

---

## Passo 15 — Rotina diária, auditoria no prazo e validação com SO₂ (15/12/2026)

**Rotina diária (`rotina_diaria.py`):** roda coleta, `features.py`, `train.py` e
`registrar_previsao.py` em ordem e para na primeira falha.

**Auditoria no prazo:** com os dados do ONS parados, a hora mais recente para prever era 11/12
10h, e a janela dela terminou em 13/12 10h. Uma previsão registrada em 14/12 com esses dados
seria posterior à própria janela. **Conferido em 15/12:** não aconteceu. A previsão de 14/12
(11:06) foi feita com dados atualizados e vale até 16/12 09h; nenhuma linha está fora do prazo.

- `IDADE_MAXIMA_PREVISAO_H = 24` no `config.py`: acima disso o `registrar_previsao.py` e a
  rotina param sem registrar, mesmo com `--forcar`.
- Linhas já registradas depois do fim da janela aparecem como "fora do prazo" na página
  Auditoria e não contam. Nenhuma linha é apagada.

**Validação com SO₂ (`validar_so2.py`):** protocolo fixado antes de ver qualquer dado de SO₂.
Uma previsão por dia (00h) contra o maior SO₂ horário das estações nas 48h seguintes.

- Critério 1: mediana no risco alto maior que no baixo, com o intervalo de 90% da diferença
  acima de zero. Critério 2: o mesmo, alto contra moderado (a dispersão acrescenta algo?).
- Se falhar, registrar assim mesmo, sem ajustar parâmetros.
- **Fonte:** a FEPAM lista três estações da Âmbar em operação em Candiota (Aeroporto, Candiota
  e Três Lagoas), todas com SO₂, e publica arquivos anuais com médias horárias por estação
  (https://fepam.rs.gov.br/dados-do-monitoramento, 2002 a 2025). **Falta confirmar** se os
  arquivos de 2024 e 2025 incluem Candiota: o relatório anual de 2024 só cobre outras sete
  estações. Se não incluírem, pedir os dados à FEPAM, à Âmbar ou ao IBAMA.
- **Fonte alternativa (15/12, sem acesso aos arquivos da FEPAM):** MonitorAr, do Ministério do
  Meio Ambiente (https://dados.mma.gov.br/dataset/ar-puro-monitorar), um zip com CSV por ano.
  `ingest_so2.py` baixa 2024 e 2025 e grava só Candiota em `data/externo/candiota_monitorar.csv`.
  Um estudo de 2026 encontrou a estação Candiota/Aeroporto sem dados novos desde 03/02/2025.
- **Coleta de 15/12 (`ingest_so2.py`):** a **Estação Seival** tem 10.690 horas de SO₂, de
  22/09/2024 a 31/12/2025 (~96% do período). A Candiota/Aeroporto só tem 96 horas e fica fora.
- **Regras de preparo (`preparar_so2.py`), fixadas antes de comparar SO₂ com o risco:** só
  Seival; só medições com flag "V" (Válido); fuso decidido pelo ciclo diário do ozônio contra o
  da temperatura, sem usar o SO₂; unidade assumida µg/m³ (não afeta os critérios).
- **Limites:** uma estação só, então o vento pode levar a pluma para outro lado; o período cai
  antes do teste do modelo de despacho, mas o SO₂ nunca foi usado no treino.
- **Hipótese a vigiar:** com chaminé alta, a inversão noturna pode segurar a pluma acima do
  solo, e o pico pode vir de manhã, quando ela se desfaz. A regra de dispersão pode falhar no
  critério 2; o script mostra a hora do dia com mais SO₂.

### 15a. Resultado da validação com SO₂ (15/12/2026): os dois critérios passaram

Estação Seival, 10.552 horas válidas, 435 dias (25/09/2024 a 30/12/2025). Horas já locais
(defasagem ozônio × temperatura de 0,0h). Maior SO₂ horário nas 48h seguintes, em µg/m³:

| Risco previsto | Dias | Mediana | Percentil 90 | Máximo |
|---|---|---|---|---|
| alto | 130 | **11,7** | 47,7 | 110,0 |
| moderado | 129 | 4,6 | 30,6 | 71,3 |
| baixo | 176 | 2,0 | 13,2 | 110,0 |

| Critério | Diferença das medianas | Intervalo de 90% | Resultado |
|---|---|---|---|
| 1. alto × baixo | +9,7 | 6,1 a 11,5 | passou |
| 2. alto × moderado | +7,1 | 2,8 a 9,8 | passou |

- **A dispersão só fez diferença com a usina gerando muito:** com despacho alto, 11,7 contra
  4,6; com despacho normal, 1,9 contra 2,1. É o que se espera se a fonte for a usina.
- **O SO₂ médio é maior às 12h, não à noite.** A regra noturna funciona como sinal do dia
  seguinte, mas a explicação "a poluição fica presa perto do solo à noite" não foi confirmada.
  Rever os textos e a orientação de evitar atividade "à noite e no início da manhã".
- **Limites:** uma estação; unidade assumida; despacho avaliado dentro do período de treino; um
  dia de risco baixo também chegou a 110. O resultado não prova efeito na saúde.
- **A conferir:** a estação tem duas coordenadas no arquivo, a mais de 10 km uma da outra.
  `conferir_so2.py` repete a análise por local e por mês e mostra o perfil horário. São
  checagens feitas depois de ver o resultado; nenhum parâmetro muda.

### 15b. Checagens do resultado (`conferir_so2.py`, 15/12/2026)

**Por coordenada da estação.** A troca acontece exatamente em 01/01/2025, na virada de um
arquivo anual para o outro. Isso sugere correção de cadastro, não mudança física (a confirmar).

| Comparação | 2024 (96 dias) | 2025 (339 dias) | Dentro do mesmo mês |
|---|---|---|---|
| alto × baixo | sem dados (9 dias de risco baixo) | **+7,1** (2,2 a 11,6): passou | alto maior em 6 de 6 meses |
| alto × moderado | +10,9 (2,0 a 15,3): passou | +3,3 (−1,6 a 8,5): **não passou** | alto maior em 7 de 9 meses |

- **Alto × baixo é sólido.** O aviso separa dias com mais e com menos SO₂.
- **Alto × moderado é uma indicação, não uma prova.** Passou no critério combinado (15a), mas
  não se sustenta só com 2025. Não afirmar que a dispersão melhora o aviso.
- **Horário:** nos dias de risco alto, o SO₂ médio é 1,3 a 1,5 µg/m³ de madrugada, sobe às 10h
  (3,5), fica entre 4,4 e 5,1 das 11h às 16h e cai depois das 17h (3,4).

**Textos corrigidos no `app_logica.py` (valem para o painel e a página do celular):** a
orientação passou de "à noite e no início da manhã" para "entre 10h e 17h"; saiu o alerta para
noites com dispersão ruim e risco baixo, porque nesses dias o SO₂ não foi maior. Nenhum
parâmetro, limiar ou regra de risco mudou. Falta um profissional de saúde revisar a orientação.

**Testes:** `validar_so2.py` e a conferência de idade passaram com dados inventados e uma
versão reduzida do `app_logica.py`. Depois, o teste de fumaça completo passou (15/12, também com
o Random Forest enxuto como produto) e os scripts rodaram nos dados reais.

---

## Passo 16 — Random Forest enxuto e diagnóstico das usinas a carvão (15/12/2026)

**Por quê:** o Random Forest completo usa 76 variáveis e folhas de 5 horas. Horas vizinhas são
quase iguais, então uma folha dessas pode representar um episódio só.

**Candidato novo, `random_forest_enxuto`** (configuração fixada antes de rodar, no `config.py`):

- 8 variáveis: média de 24h, média de 6h e tendência da geração, CMO, ENA, vento e temperatura
  previstos para 24h e dias úteis à frente;
- 500 árvores com profundidade 4 e folhas de pelo menos 100 horas;
- mesma validação, calibração e seleção dos outros. Vira o produto só se tiver o menor Brier na
  validação. Nenhum candidato saiu. O teste não decide nada.

**`diagnostico_carvao.py`:** conta, só no período de treino, quantos inícios das outras usinas a
carvão do Sul acontecem a mais de 48h dos de Candiota. Critério fixado antes: com pelo menos 30
inícios novos vale testar o treino com várias usinas; com menos, não.

**Resultado do `train.py` (15/12):** selecionado `random_forest_enxuto__completo`, calibração
sigmoide, CV Brier **0,193** (proximidade em 14/12: 0,198). Teste com 14 inícios:

| | Random Forest enxuto | Proximidade |
|---|---|---|
| Brier | 0,11 (skill +0,32) | 0,10 (skill +0,33) |
| RF melhor nos sorteios | 39% (diferença −0,011 a +0,014) | |
| Avisos confirmados | 10/57 (18%) | 4/21 (19%) |
| Avisos falsos/mês | 5,19 | **1,88** |
| Faixas baixa / média / alta do RF | 10% / 17% / 93% | |

- O Random Forest ganhou na validação e empatou no teste. Não passa nos critérios 1 e 3 do
  Passo 4: com o limiar por F1, dá quase 3 vezes mais avisos falsos.
- **Regra para decidir, só com a validação (`comparar_avisos.py`):** usar o Random Forest avisando
  a partir da faixa alta (60%, corte de 03/12) se os avisos falsos forem no máximo iguais aos da
  proximidade e ele avisar pelo menos tantos inícios. A ideia surgiu depois de ver o teste, e
  isso deve ser dito.

**Resultado do `comparar_avisos.py` (só validação, 34 inícios): NÃO PASSOU.**

| Opção | Avisos | Confirmados | Falsos/mês | Inícios avisados |
|---|---|---|---|---|
| **Proximidade, limiar F1** | 44 | 16 | **1,80** | 17 |
| Random Forest, limiar F1 | 68 | 19 | 3,15 | 19 |
| Random Forest, faixa alta | 52 | 15 | 2,38 | 15 |

| Brier por dobra | 2 | 3 | 4 | 5 | 6 | Média |
|---|---|---|---|---|---|---|
| Proximidade | 0,184 | 0,073 | 0,314 | 0,219 | 0,198 | 0,198 |
| Random Forest enxuto | 0,257 | 0,070 | 0,249 | 0,219 | 0,170 | 0,193 |

Pela regra, a proximidade ficaria como produto: a vantagem do Random Forest no Brier é pequena
e instável (pior na dobra 2, melhor na 4), e ele falha no critério 3 do Passo 4 (avisos falsos).

### 16a. Decisão da equipe: Random Forest enxuto como produto

A equipe decidiu usar o Random Forest enxuto **pelo requisito "ML at the core" do desafio**, e
não porque ele passou na regra. Isso deve ser dito na apresentação.

- `PRODUTO_FIXO = "random_forest_enxuto__completo"`: o produto não troca sozinho entre rodadas.
- `LIMIAR_AVISO_PRODUTO = 0.60`: avisa só na faixa alta. Na validação, 2,4 avisos falsos por mês
  contra 3,2 com o limiar por F1; em troca, avisa 15 dos 34 inícios, e não 19.
- **Custo conhecido:** na validação, 0,6 aviso falso a mais por mês que a proximidade e 2
  inícios avisados a menos.
- **Auditoria:** até 15/12 as previsões são da proximidade (e uma do Random Forest antigo); a
  partir de 16/12, do Random Forest enxuto. Não somar os acertos dos dois.
- **SO₂ (Passo 15):** os resultados foram obtidos com a proximidade. O alerta entra no cálculo
  do risco, então é preciso rodar `validar_so2.py` de novo, com o mesmo protocolo, e registrar o
  resultado novo. O modelo terá sido treinado com esse período.

### 16b. Resultados com o Random Forest enxuto como produto (15/12/2026)

**Teste (14 inícios), avisando na faixa alta:**

| | Random Forest enxuto | Proximidade |
|---|---|---|
| Brier | 0,11 | 0,10 (RF melhor em 39% dos sorteios) |
| Avisos confirmados | 5/21 (12–41%) | 4/21 (9–36%) |
| Avisos falsos (total) | 16 | 17 |
| Antecedência mediana | 40h | 40h |

Na prática, empate. O corte de 60% foi mantido pela validação (16a), mas a ideia surgiu depois de
ver o teste; este resultado vale como descrição, não como prova.

**SO₂, mesmo protocolo do Passo 15 (435 dias):**

| Risco previsto | Dias | Mediana | Percentil 90 | Máximo |
|---|---|---|---|---|
| alto | 115 | **12,1** | 50,1 | 110,0 |
| moderado | 119 | 4,6 | 30,6 | 71,3 |
| baixo | 201 | 2,1 | 14,8 | 110,0 |

- Alto × baixo: +10,0 (5,8 a 12,1), passou. Alto × moderado: +7,6 (2,6 a 10,8), passou.
- O modelo foi treinado com esse período, o que pode favorecer o alerta. O SO₂ não entrou no
  treino.

**Por período (`conferir_so2.py`, repetido com o Random Forest):**

| Comparação | 2024 (96 dias) | 2025 (339 dias) | Dentro do mesmo mês |
|---|---|---|---|
| alto × baixo | +3,0 (−2,8 a 7,2): **não passou** | **+7,8** (2,9 a 12,2): passou | 6 de 7 meses |
| alto × moderado | +11,1 (1,5 a 15,4): passou | +4,0 (−1,2 a 9,8): **não passou** | 7 de 9 meses |

- Em 2024, o Random Forest classificou 23 dias como risco baixo, com mediana de 10,5 µg/m³. Com a
  proximidade eram 9 dias, com mediana de 2,1. Ou seja, ele deixou de avisar em dias com SO₂ mais
  alto. É um custo do modelo e do corte de 60%; nenhum dos dois foi mudado por causa disso.
- Horário: nos dias de risco alto, o SO₂ médio fica entre 3,6 e 5,4 das 10h às 17h e perto de 1,5
  de madrugada. A orientação à UBS não muda.

**Resultado do `diagnostico_carvao.py`:** 93 inícios novos (mínimo combinado: 30): **vale testar**.

- Candiota (soma): 66 inícios no treino. Sozinhas, Candiota III tem 66 e Pampa Sul, 105.
- Jorge Lacerda aparece com dois conjuntos de nomes (A, B, C e I e II, III, IV) e limiares quase
  iguais. Parecem as mesmas unidades renomeadas: juntar os nomes antes de treinar.
- O teste fica como próximo passo, em script separado e sem trocar o produto, para não misturar
  modelos na auditoria.

---

## Passo 17 — Risco × internações respiratórias, DATASUS (16/12/2026): inconclusivo

Regras em `PROTOCOLO_SAUDE.md`; scripts `ingest_sih.py` e `validar_saude.py`. Foram 919 dias, de
22/01/2024 a 28/07/2026: 144 de risco alto, 233 moderado e 542 baixo. Só 15 meses têm dias de
risco alto e baixo. RR = razão de taxas de internação de D+1 a D+3, com mês/ano, dia da semana e
temperatura descontados.

| Análise | RR alto × baixo | Intervalo de 90% | RR detectável |
|---|---|---|---|
| **Respiratórias (principal)** | **0,96** | 0,83 a 1,11 | 1,25 |
| Lesões (controle) | 1,01 | 0,87 a 1,21 | 1,29 |
| Respiratórias sem Bagé (descritivo) | 0,90 | 0,75 a 1,05 | 1,30 |
| Menores de 5 anos (descritivo) | 0,96 | 0,78 a 1,24 | 1,41 |
| 60 anos ou mais (descritivo) | 0,95 | 0,75 a 1,11 | 1,34 |

- **Inconclusivo:** o intervalo inclui 1. Não encontramos associação, e isso não prova que não há
  efeito: só um aumento de uns 25% ou mais seria bem detectado.
- O controle não subiu, então esse teste não aponta viés no método.
- A média simples é maior no risco alto (12,78 contra 11,79 internações em 3 dias), mas a diferença
  some com os ajustes. Não usar a média simples como evidência.
- **Queda em 2026:** de janeiro a julho, as internações respiratórias foram 588, contra 880 em 2025
  (−33%). As lesões ficaram estáveis (371 contra 355), o que sugere que não é falta geral de
  registros. A causa não é conhecida. Essa checagem foi feita depois de ver o resultado; 2026
  continua na análise.
- **Ordem dos registros:** commit do protocolo às 09:24:50; arquivo das internações salvo às
  09:30:10 (horário da última execução do `ingest_sih.py`). Protocolo e scripts não mudaram depois
  do commit.
- Nenhum parâmetro do sistema muda por causa deste resultado.

---

## Passo 18 — Teste de fontes novas do ONS (17/12/2026): nenhuma passou

Script `testar_fontes_novas.py`, só na validação (34 inícios). Cada grupo entrou sozinho no Random
Forest enxuto. Critério fixado antes de rodar: Brier pelo menos 0,005 menor, melhora em 4 das 5
dobras, sem mais avisos falsos por mês e sem menos inícios avisados.

| Grupo | Brier | Dobras melhores | Falsos/mês | Inícios avisados | Resultado |
|---|---|---|---|---|---|
| Modelo atual | 0,192 | — | 2,44 | 15 | — |
| Disponibilidade das usinas (principal) | 0,182 | 3 de 5 | 2,18 | 15 | não passou |
| Motivo do despacho, só o verificado (exploratório) | 0,191 | 3 de 5 | 2,31 | 14 | não passou |
| Geração separada por usina (exploratório) | 0,195 | 3 de 5 | 2,12 | 16 | não passou |

- A disponibilidade só falhou no mínimo de 4 dobras. O ganho se concentra na dobra 2 (0,256 para
  0,204); sem ela, a média das outras quatro fica um pouco pior que a do modelo atual.
- As fontes novas saem com as mesmas 36h de atraso da geração (medido em 17/12).
- As colunas do plano do ONS (`val_prog*`) não foram usadas: são descartadas no download.
- **Limite:** o ONS pode revisar a disponibilidade depois de publicar, então o histórico pode
  parecer melhor do que era na hora da previsão.
- O produto não muda. Testar a disponibilidade de novo quando houver mais dados.

---

## Próximos passos

| # | Tarefa | Responsável | Situação |
|---|---|---|---|
| 7 | Coleta real (`ingest_previsao.py`) e conferência das colunas da API | Felipe | `wind_speed_10m` coletado em 14/12 (13a); **atualizar o ONS (`ingest.py`): estava 106h atrasado** |
| 8 | `features.py` + `train.py` nos dados reais; comparar com os 3 critérios do Passo 4 | João | 6ª rodada feita (13a): produto mantido; dispersão desfavorável em 37,6% das horas |
| 9 | App: conferir no navegador | Juliano | interface nova no ar (Passo 14); publicar a página do celular (`PWA.md`) e testar em Android e iPhone |
| 10 | Auditoria prospectiva diária (`registrar_previsao.py` → `auditoria/previsoes.csv`) | Marina | usar `rotina_diaria.py` todo dia (Passo 15). Em 15/12: 4 registros, nenhum fora do prazo; os 2 conferidos são da mesma janela (11 a 13/12), sem alerta |
| 11 | Confirmar a previsão do tempo com os mentores; slides | Thirza | levar o novo enquadramento: risco de concentração = despacho × dispersão |
| — | Validação externa com o SO₂ das estações de Candiota (FEPAM; IBAMA se faltar) | Thirza / Marina | feita (15a e 15b): alto × baixo sólido, alto × moderado inconclusivo em 2025; revisar a orientação de horário com um profissional de saúde |
| — | Testar o treino com cada usina a carvão do Sul em separado (Passo 16b), sem trocar o produto | João | depois da apresentação |
| — | Decidir o enquadramento: "período crítico em curso ou começando em até 48h" | equipe | pendente |
| — | Investigar fonte quase em tempo real do ONS (geração por fonte no site) | Felipe | pendente |
| — | Levantar municípios e UBSs da região de Candiota cobertos pelo alerta | Thirza | pendente |
| — | Futuro: concentração de poluentes como alvo, se surgir medição horária pública perto de Candiota | equipe | depois da apresentação |
| — | Futuro: modelo de acionamento da UTE Canoas (diesel) | equipe | depois da apresentação |
