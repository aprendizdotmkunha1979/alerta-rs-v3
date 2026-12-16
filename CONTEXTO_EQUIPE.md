# Contexto do projeto para a equipe — Alerta Termelétrico RS (V3.2)

> Documento de integração. Leia antes de mexer no código, nos dados ou nos slides.
> Estado em **16/12/2026**, versão da apresentação (**v3.2**). Atualize a seção "Histórico de
> decisões" quando decidir algo novo.
> O `PASSO_A_PASSO.md` tem todos os detalhes. O `LEIA_V3.md` parou em 14/12 e vale só como
> histórico: o produto mudou depois dele.

---

## 1. Em uma frase

Avisar as UBSs da **região de Candiota (RS)**, com até **48h** de antecedência, sobre a
**possibilidade de concentração de poluentes perto do solo**, para que se preparem para um
possível aumento de casos respiratórios.

**Risco de concentração = despacho × dispersão** (Passo 13):

- **despacho:** a geração das usinas a carvão de Candiota (Candiota III e Pampa Sul, ~94% da
  geração fóssil do RS) está ou vai entrar num **período crítico**? É prevista pelo modelo de ML;
- **dispersão:** a **previsão do tempo** indica noite com vento fraco e céu limpo, condição de
  inversão térmica? É uma regra física, fora do modelo.

| Despacho | Dispersão prevista | Risco |
|---|---|---|
| Período crítico ou alerta de início | Desfavorável | **Alto** |
| Período crítico ou alerta de início | Favorável ou sem previsão | **Moderado** |
| Sem período crítico nem alerta | Qualquer | **Baixo** |

**O que o sistema prevê:** geração em MWmed (indicador operacional de emissões) e condições de
dispersão.
**O que NÃO faz:** medir a concentração de poluentes ou prever crises clínicas.

**O produto do despacho (desde 15/12):** **Random Forest enxuto**, com 8 variáveis, calibração
sigmoide e aviso a partir de 60% (faixa alta). Em hora calma, o app mostra a probabilidade
calibrada de o período crítico começar em até 48h, a faixa de confiança (baixa < 30%, média
30–60%, alta ≥ 60%) e o acerto histórico da faixa no teste. Ver `APP.md`.

**Período crítico:** média da geração de Candiota em 24h acima do percentil 75 do treino
(608 MWmed).

Requisitos do desafio (CBL RIA 26): ML no centro, sem LLM como solução, dados coletados
pela equipe, LGPD, Python + uv + Ruff + Git/GitHub + MLflow.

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

**Estes são os números dos slides.** A rotina diária treina o modelo de novo e pode mudar os
números do teste. Para demonstrar, use a cópia congelada (seção 4).

### 2a. Modelo de despacho (Passo 16b, 15/12; 14 inícios no teste)

| | Random Forest enxuto (produto) | Regra de proximidade |
|---|---|---|
| Brier (menor = melhor) | 0,106 | 0,104 |
| Avisos confirmados | 5/21 (24%; intervalo 12–41%) | 4/21 (19%; 9–36%) |
| Avisos falsos por mês | 1,8 | 1,9 |
| Antecedência mediana (só dos inícios avisados) | 40h | 40h |

- **No teste, empate.** O Random Forest teve Brier menor em 39% dos sorteios.
- **Na validação:** Brier de 0,193 contra 0,198 da regra, mas 2,4 avisos falsos por mês contra 1,8.
  Ele não passou na regra fixada para adotá-lo.
- **A equipe o escolheu pelo requisito de ML do desafio.** Isso deve ser dito na apresentação.
- **Faixas no teste:** baixa 10%, média 17%, alta 93%. São **horas**, não avisos: muitas já estavam
  em período crítico que o ONS ainda não tinha publicado. Não dizer "acertamos 93%".

**Mensagem:** testamos do simples ao complexo com o mesmo protocolo e mostramos o empate. O maior
limite é o atraso dos dados: de 48h para 36h, os dois métodos melhoraram.

### 2b. Risco previsto × SO₂ medido (Passos 15 e 16b; Estação Seival, 435 dias)

| Risco previsto | Dias | Mediana do maior SO₂ em 48h |
|---|---|---|
| Alto | 115 | **12,1 µg/m³** |
| Moderado | 119 | 4,6 |
| Baixo | 201 | 2,1 |

- **Alto × baixo:** passou no conjunto e em 2025; em 2024 (96 dias), não.
- **Alto × moderado:** passou no conjunto, mas não em 2025. É indício, não prova, de que a dispersão
  melhora o aviso.
- **O SO₂ é maior entre 10h e 17h**, não à noite. Não dizer "a poluição fica presa à noite".
- Limites: uma estação só; unidade assumida; o modelo foi treinado com esse período.

### 2c. Risco previsto × internações respiratórias (Passo 17, 16/12; DATASUS)

**Inconclusivo.** Razão de taxas alto × baixo de **0,96** (intervalo de 90%: 0,83 a 1,11), com 919
dias. Não encontramos associação, e isso não prova que não há efeito: só um aumento de uns 25% ou
mais seria bem detectado. As regras foram registradas no Git antes do download dos dados
(`PROTOCOLO_SAUDE.md`).

### 2d. Dispersão prevista × clima observado (Passo 13a)

Desfavorável em 37,6% das horas com previsão. A previsão pega 65% das horas desfavoráveis
observadas, e 37% das que ela marca se confirmam: erra para o lado da cautela.

### 2e. O que dizer e o que não dizer

| Pode dizer | Não dizer |
|---|---|
| "O risco alto coincidiu com mais SO₂ medido" | "O sistema mede a poluição" |
| "5 de 21 avisos se confirmaram" | "Acertamos 93%" |
| "Período crítico em curso ou começando em até 48h" | "Avisamos sempre com 40h de antecedência" |
| "O efeito na saúde ainda não foi demonstrado" | "O alerta reduz (ou prevê) internações" |
| "O modelo empata com a regra simples" | "O ML foi melhor que a regra" |

### 2f. Evolução (para o slide de histórico)

| Quando | Produto | Resultado |
|---|---|---|
| V2.4, ONS em dia | Random Forest + plano do ONS, 24h | 18/26 avisos (69%) × 17/30 da regra |
| V2.4, 48h de atraso | O mesmo | empate: 17/29 × 17/29 |
| V3, 11/12 | Random Forest completo, 36h de atraso, RS inteiro | Brier 0,122 × **0,100** da regra |
| V3, 11 a 14/12 | Média de 24h calibrada, só Candiota | menor Brier na validação até ali |
| **V3.1, 15/12** | **Random Forest enxuto, só Candiota** | **empate com a regra (2a)** |

O plano do ONS foi vetado pelos mentores em 03/12. As rodadas não usam o mesmo alvo nem o mesmo
teste: não comparar os números entre linhas. Detalhes nos Passos 9 a 16.

Várias decisões foram tomadas depois de ver o teste. A avaliação limpa é a **auditoria diária**, que
em 15/12 tinha só 4 registros: ainda não prova acerto.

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
train.py ───────────────┤   regra × Random Forest × logística, calibrados e comparados por Brier;
                        │   produto fixo no config.py (PRODUTO_FIXO)
                        ▼
   models/modelo_alerta.joblib + alerta_metadata.json, artifacts/, MLflow (mlruns/)
                        │
        ┌───────────────┴──────────────┐
        ▼                              ▼
app.py (Streamlit)            registrar_previsao.py ──► auditoria/previsoes.csv (Git)
risco = despacho × dispersão           └──► site/ (página do celular)

Validação, fora do treino:
   ingest_so2.py → preparar_so2.py → validar_so2.py → conferir_so2.py   (SO₂, MonitorAr)
   ingest_sih.py → validar_saude.py                                     (internações, DATASUS)
```

| Arquivo | Para que serve | Quando mexer |
|---|---|---|
| `config.py` | **Todos os parâmetros** (horizonte, limiar, atraso, faixas, calibração, dispersão, produto) | Sempre que quiser mudar um número |
| `ingest_previsao.py` | Previsões já emitidas (rodadas de 2 e 3 dias antes) | Novas variáveis ou polos de previsão |
| `features.py` | Dataset: limpeza, junção, atraso, atributos, dispersão prevista, estado, alvo, divisão; horas recentes | Novas variáveis ou regras de limpeza |
| `train.py` | Modelos, calibração, limiar de aviso, faixas, métricas do teste | Novos modelos ou métricas |
| `calibracao.py` | `Calibrador` e `faixa_de` (o joblib precisa deles) | Novo método de calibração |
| `app_logica.py` / `app.py` | Regras e textos do painel / interface Streamlit | Telas e textos |
| `gerar_pwa.py` | Página do celular para as UBSs (`PWA.md`) | Página do celular |
| `rotina_diaria.py` | Coleta, features, treino e registro, em ordem | Rotina da auditoria |
| `registrar_previsao.py` | Confere modelo × dados e grava a previsão atual | Formato da auditoria |
| `validar_so2.py`, `validar_saude.py` | Validações externas, com regras fixadas antes | Não mexer depois de ver o resultado |
| `testes/teste_fumaca.py` | Pipeline inteiro em dados sintéticos (CI) | Quando mudar a estrutura dos dados |

---

## 4. Começando (setup)

Ver `CONTRIBUTING.md` para Git, branches e PRs.

```bash
git clone <repo> && cd alerta-rs-v3
uv sync
uv run pre-commit install
uv run python testes/teste_fumaca.py        # confere a instalação (~2 min, sem internet)
uv run python rotina_diaria.py              # coleta, features, treino e registro
uv run streamlit run app.py                 # http://localhost:8501
uv run mlflow ui                            # http://127.0.0.1:5000
```

**Rotina diária de auditoria:** `rotina_diaria.py` → commit do `auditoria/previsoes.csv` e do
`site/`. Detalhes no `APP.md` e no `PWA.md`.

**Cópia da apresentação:** o modelo e os dados não ficam no Git. A demonstração usa a pasta
`alerta-rs-v3-apresentacao`, congelada em 16/12. Nela, só abrir o painel: **não** rodar a rotina
nem o treino. O aviso amarelo de dados antigos é esperado; demonstrar pela página *Simulação*.

Resultados: `models/alerta_metadata.json`, `artifacts/comparativo.csv`,
`artifacts/faixas_produto.csv`, `artifacts/confiabilidade_teste.png`,
`artifacts/importancias_*.csv`, `artifacts/validacao_so2.json`, `artifacts/validacao_saude.json`,
o MLflow e, para a dispersão, o `cleaning_history.json`.

---

## 5. Regras da equipe

1. **Parâmetros só no `config.py`.**
2. **Antes de commitar:** `uv run ruff check . && uv run ruff format .` (o pre-commit faz isso).
3. **Não commitar dados nem modelos.** Exceções versionadas: `ingestion_manifest.json`,
   `cleaning_history.json`, `models/alerta_metadata.json`, `auditoria/previsoes.csv` e `site/`. Os
   totais de internações (`data/raw/sih/`) nunca vão para o Git.
4. **Nunca escolher nada olhando o teste.** Modelo, janela, calibração, limiar de aviso e
   faixas são decididos com a validação walk-forward dentro do treino. Os parâmetros da
   dispersão foram fixados pelo conhecimento do problema. Se uma decisão vier depois de ver o
   teste, dizer isso.
5. **Checklist anti-vazamento para qualquer variável nova:**
   - Na hora t, esse valor já existiria no mundo real? (publicação, atraso de 36h do ONS,
     revisões)
   - É calculado só com o passado (`shift`, `rolling` sem `center`)?
   - Foi calculado na grade horária contínua, antes do `dropna`?
   - Teste rápido: alterar o futuro não pode mudar o valor da variável em t.
   - Se é só para avaliação (como `estado_critico_real`) ou para o aviso e não para o modelo
     (como `disp_prev_*`), está em `COLUNAS_FORA_DO_MODELO`?
6. **Compare sempre com a regra de proximidade.** A regra original era: um modelo que não bate a
   regra não entra no produto. O Random Forest enxuto é uma **exceção assumida** (Passo 16a), pelo
   requisito de ML do desafio.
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
| MonitorAr (MMA) | SO₂ horário, Estação Seival | **Só validação.** De 22/09/2024 a 31/12/2025 |
| DATASUS | SIH-SUS, internações do RS | **Só validação.** Somadas por dia; os registros individuais são apagados |

**Variáveis do Random Forest enxuto:** média de 24h, média de 6h e tendência da geração de Candiota;
CMO do Sul; ENA do Sul; vento previsto nos parques eólicos e temperatura prevista em Candiota para
24h; dias úteis nos próximos 2 dias.

**Tratamentos já decididos (não refazer):**

- Usinas do alvo com valor vazio, por usina: lacuna ≤ 6h repete o último valor; até
  7 dias vira NaN se a usina gerava e 0 se estava parada; > 7 dias = fora de operação (0).
- CMO preenchido para frente até 24h; demais horárias 6h; diárias 72h.
- **Atraso de 36h do ONS** (medido; era 48h até 11/12): na hora t, geração, CMO, carga, EAR e
  ENA só até t − 36h. Clima observado, previsão do tempo e calendário não atrasam.
- **Previsão do tempo:** janela (t, t+24h] pela rodada de 2 dias antes; (t+24h, t+48h] pela de
  3 dias antes. As duas foram emitidas até t − 24h (folga para a publicação). Antes de 2024
  os atributos ficam vazios e `previsao_sem_dado = 1`.
- **Polos de previsão:**
  - Candiota: temperatura e vento a 10 m (dispersão);
  - eólicos (Osório e Santa Vitória do Palmar): vento a 100 m;
  - chuva: média dos três polos.
- **Dispersão prevista:** 1 ponto para cada condição: vento a 10 m < 9 km/h, amplitude térmica de
  24h > 10 °C e noite (20h–08h).
  - Hora desfavorável: índice = 3, as três condições juntas.
  - Dispersão desfavorável: ≥ 6 horas desfavoráveis em 0–24h ou 24–48h.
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
| Comparação por **Brier** com calibração transferida entre dobras (03/12) | O produto é uma probabilidade; o Brier mede a qualidade dela |
| Faixas 30% e 60% fixadas **antes** do teste (03/12) | A UBS vê o acerto medido da faixa, não a probabilidade bruta |
| `calibracao.py` separado do `train.py` (04/12) | Classe definida num script vai para o joblib como `__main__.Calibrador`, que o app não abre |
| App lê o joblib direto; `preparar_app.py` removido (04/12) | Uma etapa a menos; o app confere o Brier com o `alerta_metadata.json` |
| Inícios do teste contados pelo **estado real** (11/12) | Pelo estado conhecido, cada evento aparecia 48h atrasado e a antecedência saía sempre 48h |
| Métrica `positivos_ja_criticos_pct` no teste (11/12) | Mostra quanto do alvo é período que já começou mas o ONS ainda não publicou |
| Alerta **só de Candiota**; Canoas e Uruguaiana fora (11/12) | Candiota = 94% da geração fóssil do RS; Canoas (diesel) desligada 96% do tempo. Decisão de escopo |
| Atraso do ONS de 48h para **36h** (11/12) | Medido nas fontes: 36h em 02/12, 35h em 11/12. Decidido depois de ver o teste, mas é um fato, não um ajuste |
| Calibração isotônica **ou** sigmoide, a de menor Brier na validação (11/12) | A faixa média ficou mal calibrada no teste; a escolha é feita só com o treino |
| Intervalos de 90% no teste por blocos de 7 dias (11/12) | Com poucos inícios, porcentagens soltas enganam |
| ~~Produto = média de 24h calibrada (11 a 14/12)~~ | Menor Brier na validação até ali. **Substituída em 15/12** |
| Foco do produto: **possibilidade de concentração de poluentes** = despacho × dispersão (14/12) | O despacho é condição; a atmosfera pode espalhar ou segurar a poluição |
| **Dispersão prevista** fora do modelo de despacho (14/12) | Inversão térmica não faz a usina gerar mais; a dispersão entra na decisão do aviso |
| Hora desfavorável = as três condições juntas; dispersão desfavorável = ≥ 6 horas numa janela (14/12) | Assinatura da inversão radiativa. Com "≥ 2 condições", a camada ficou ligada 100% do tempo no fumaça. Fixado sem olhar resultado |
| Concentração (CAMS) **não** usada como alvo (14/12) | ~45 km de resolução, inventário de emissões com médias mensais e sem arquivo de previsões já emitidas |
| Orientação à UBS de "à noite" para **"entre 10h e 17h"** (15/12) | Horário em que o SO₂ medido foi maior. Falta revisão de um profissional de saúde |
| **Produto = Random Forest enxuto**, fixo no `config.py` (15/12) | Requisito de ML do desafio. Não passou na regra de avisos falsos na validação (2,4 × 1,8 por mês) |
| Aviso a partir de **60%** (faixa alta) (15/12) | Na validação, menos avisos falsos que o limiar por F1 (2,4 × 3,2). A ideia surgiu depois de ver o teste |
| Não somar a auditoria de modelos diferentes (15/12) | Até 15/12 as previsões são de outros modelos; desde 16/12, do Random Forest enxuto |
| Validação com internações registrada antes dos dados (16/12) | Evita ajustar as regras ao resultado, que foi inconclusivo |
| **Versão v3.2 congelada para a apresentação** (16/12) | Retreinar muda os números do teste, e eles deixariam de bater com os slides |

**Herdadas da V2 (continuam valendo)**

| Decisão | Motivo |
|---|---|
| Limiar por **F1**, não F2 (hoje só nos modelos de comparação) | Com ~50% de positivos, o F2 levava a alertar 99% do tempo |
| HistGradientBoosting fora | Escolhia limiares de 0,003–0,05 e gerava até 4× mais alarmes falsos |
| Regressão logística como alternativa | Mostra se o problema é linear (na V2.4 não era) |
| Vazios das usinas tratados por usina | Zerar derrubava o total; descartar apagava 7 meses |
| "Dia crítico" pela **média de 24h** | A série horária oscila no limiar (42% dos períodos < 6h) |
| Avisos a < 12h um do outro contam como um | Uma UBS não recebe um aviso novo a cada poucas horas |
| Fim do período crítico fora do produto | Nenhum modelo superou a regra simples |
| Auditoria prospectiva versionada no Git | O horário do commit prova que a previsão veio antes do resultado |

---

## 8. Limitações conhecidas

- **Concentração não é medida pelo sistema.** O risco combina geração e uma regra de dispersão. O
  SO₂ medido serviu só para validar, em uma estação.
- **Efeito na saúde não demonstrado.** O cruzamento com internações foi inconclusivo, e casos leves
  atendidos na UBS não aparecem nessa base.
- **Dispersão é uma heurística.** Vento fraco, amplitude térmica alta e noite indicam
  condições de inversão, mas não a comprovam (não há sondagem vertical da atmosfera).
- **O modelo não supera a regra simples.** No teste, os dois empatam.
- **O alvo mistura antecipação e atraso de publicação.** Numa parte das horas "calmas" o período já
  começou de verdade, e o modelo acerta sem antecipar nada (55% a 64% das horas com alvo 1 nas
  rodadas reais de 11 a 14/12). Dizer "período crítico em curso ou começando em até 48h".
- **Poucos eventos no teste** (14): trate as porcentagens como aproximadas.
- **Previsão do tempo só a partir de 2024.**
- **Mudança de regime:** a geração de Candiota passou a operar alta a partir do fim de 2024.
- **Revisões:** o ONS pode revisar os dados depois de publicar.
- **Calibração:** o calibrador é ajustado em previsões de modelos treinados com menos dados que
  o modelo final.

---

## 9. Próximos passos

| Tarefa | Responsável | Situação |
|---|---|---|
| Rotina diária e commit da auditoria | Marina | todo dia, na pasta original |
| Slides com os números da seção 2 | Thirza | pendente |
| Escolher o caso da demonstração na página *Simulação* | Juliano | pendente |
| Testar a página do celular em Android e iPhone | Juliano | pendente |
| Revisar com um profissional de saúde a orientação "entre 10h e 17h" e as ações | Thirza | pendente |
| Levantar municípios e UBSs cobertos pelo alerta | Thirza | pendente |
| Testar o treino com outras usinas a carvão do Sul | João | depois da apresentação |
| Investigar fonte quase em tempo real do ONS | Felipe | depois da apresentação |

**Feito:** validação com SO₂ (Passos 15 e 16b); validação com internações (Passo 17); painel
conferido no navegador em 16/12 (páginas *Previsão atual* e *Sobre o modelo*).

---

## 10. Glossário

| Termo | Significado |
|---|---|
| **ONS** | Operador Nacional do Sistema Elétrico: decide quais usinas geram e quanto |
| **CMO** | Custo marginal de operação; sinal de preço da energia |
| **EAR / ENA** | Energia armazenada nos reservatórios / energia natural afluente (chuva) |
| **Estado conhecido** | Período crítico ou calmo pelo último dado publicado do ONS (36h atrás) |
| **Estado real** | O mesmo, calculado sem o atraso; só para avaliação |
| **Vazamento** | O modelo usar, sem querer, informação que ainda não existiria na hora da previsão |
| **Calibração** | Ajuste que faz "70%" significar "aconteceu em ~70% das vezes" |
| **Brier** | Erro quadrático médio da probabilidade (menor = melhor) |
| **Brier skill** | Ganho sobre prever sempre a taxa média (> 0 = melhor) |
| **Faixa de confiança** | Baixa, média ou alta, pela probabilidade calibrada |
| **Regra de proximidade** | Comparação simples: quanto mais perto do limiar está a média de 24h, maior o risco |
| **Walk-forward** | Validação em blocos de tempo sucessivos, treinando só com o passado |
| **Purga** | Intervalo de 168h entre treino e teste para evitar vazamento |
| **Previous Runs** | API do Open-Meteo com a previsão como era conhecida N dias antes |
| **Auditoria prospectiva** | Registrar a previsão antes do resultado e conferir depois |
| **Inversão térmica** | Camada de ar quente acima de ar frio perto do solo, comum em noites calmas e de céu limpo; dificulta a mistura vertical do ar |
| **Dispersão prevista** | Horas das próximas 48h com previsão de condições de inversão |
| **Risco de concentração** | Despacho × dispersão: alto, moderado ou baixo |
| **SO₂** | Dióxido de enxofre, poluente ligado à queima de carvão |
| **Razão de taxas (RR)** | Quantas vezes a taxa no risco alto é maior que no baixo; 1 = igual |

---

## 11. Usando o Claude neste projeto

Os arquivos de código mais recentes estão em `claude/v3/`. Ao pedir ajuda, diga qual arquivo
está usando e mande o `cleaning_history.json` ou o `alerta_metadata.json` quando a pergunta
for sobre resultados.
