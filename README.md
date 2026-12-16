# Sistema Preditivo de Alerta Termelétrico e Saúde Respiratória (RS) — V3

CBL RIA 26. Avisa as UBSs da **região de Candiota (RS)**, com até **48h** de antecedência, sobre
a **possibilidade de concentração de poluentes perto do solo**, para que se preparem para um
possível aumento de casos respiratórios. O aviso combina duas camadas:

1. **despacho:** a geração das usinas a carvão de Candiota (Candiota III e Pampa Sul, ~94% da
   geração fóssil do RS) está ou vai entrar num **período crítico**? É prevista pelo modelo;
2. **dispersão:** a **previsão do tempo** indica atmosfera que não dispersa (noite com vento
   fraco e céu limpo, condição de inversão térmica)?

Desde 11/12 o alerta é só de Candiota: a UTE Canoas (diesel) fica desligada 96% do tempo e
não entra (ver Passo 10 do `PASSO_A_PASSO.md`). A camada de dispersão entrou em 14/12 (Passo 13).

O sistema prevê **geração em MWmed** (indicador operacional de emissões) e **condições de
dispersão**. Ele **não mede** a concentração de poluentes nem prevê crises clínicas.

Requisitos do desafio: ML no centro da solução, sem LLM como solução, dados coletados pela
equipe, LGPD, Python + uv + Ruff + Git/GitHub + MLflow.

## O produto

**Período crítico:** a média da geração das usinas de Candiota nas últimas 24h está acima do
limiar (percentil 75 do treino). A 1ª e a 2ª rodada abaixo usam o RS inteiro; a 3ª, só Candiota.

**Pergunta da UBS:** "Nas próximas 48h, há risco de a poluição de Candiota se concentrar perto
do solo?"

**Resposta do sistema** (página *Previsão atual* do app):

| Item | Como é calculado |
|---|---|
| **Risco de concentração** | **alto** = período crítico ou alerta de início + dispersão desfavorável; **moderado** = período crítico ou alerta, com dispersão favorável ou sem previsão; **baixo** = sem período crítico nem alerta |
| Dispersão prevista | horas previstas com vento a 10 m < 9 km/h + amplitude térmica de 24h > 10 °C + noite, em Candiota; desfavorável com ≥ 6 horas numa das janelas (0–24h, 24–48h) |
| Probabilidade de início em até 48h | Random Forest enxuto (8 variáveis) calibrado, fixado como produto em 15/12 (Passo 16a) |
| Faixa de confiança | baixa (< 30%), média (30–60%) ou alta (≥ 60%), cortes fixados antes do teste |
| Acerto histórico da faixa | % das horas do teste com aquela faixa em que o período crítico começou de fato |
| Alerta de início | probabilidade na faixa alta (≥ 60%) |

Exemplo de frase para a UBS: "Nos testes, quando o índice foi ALTA, o período crítico
começou em até 48h em X% das vezes."

**Dados usados na hora t:**

- ONS (geração, CMO, carga, EAR, ENA): só até **t − 36h**, o atraso medido dos dados
  abertos (era 48h até 11/12);
- clima observado em Candiota: até t;
- previsão do tempo já emitida (Open-Meteo Previous Runs): só rodadas publicadas até t − 24h.
  Entra como atributo do modelo de despacho e, separada, na camada de dispersão;
- calendário de t e dos próximos 2 dias (feriados, dias úteis).

O plano de despacho do ONS **não** é usado (vetado pelos mentores em 03/12).

## Resultados

**Dados reais, 1ª rodada (11/12/2026; atraso de 48h, calibração isotônica):** teste de 04/03
a 07/12/2026, 18 inícios reais.

| | Random Forest (selecionado) | Regra de proximidade |
|---|---|---|
| Brier (menor = melhor) | 0,144 (skill +0,23) | **0,120** (skill +0,36) |
| Avisos confirmados | 10/41 (24%) | 9/29 (31%) |
| Avisos falsos/mês | 3,4 | **2,2** |
| Acerto da faixa alta / média / baixa | 77% / 11% / 10% | — |

Nenhum dos três critérios abaixo passou: com os dados abertos do ONS atrasados, o modelo
não superou a regra simples (mesma conclusão da V2.4). Além disso, 64% das horas calmas com
alvo 1 já estavam críticas de verdade: o sistema acerta sobretudo períodos que já
começaram sem o ONS publicar. Depois disso vieram as mitigações do Passo 9b (atraso de
36h, calibração escolhida pela validação, intervalos de 90%).

**2ª rodada (11/12, atraso de 36h, sigmoide):** Brier RF 0,122 × regra 0,100 (RF melhor em só
10% dos sorteios do bootstrap); avisos 10/41 × 9/29; faixa alta 76% (intervalo 63–89%) ×
baixa 8% (2–17%). Reduzir o atraso melhorou os dois; o modelo continua sem superar a regra.
**O gargalo é o acesso aos dados, não o modelo.** Detalhes no `PASSO_A_PASSO.md` (Passo 9).

**3ª rodada (11/12, só Candiota, 36h, RF ponderado com sigmoide):** Brier RF 0,108 × regra
0,11 (empate: RF melhor em 33% dos sorteios); avisos 6/35 × 5/21, falsos 3,2 × 1,8 por mês.
Faixas bem separadas: baixa 9% (4–16%), média 71% (50–84%), alta 89% (70–100%). Na validação
o RF ficou pior que prever a taxa média (CV Brier 0,241 × 0,234): resultado instável entre
períodos. Detalhes no Passo 10c.

**Produto final do despacho (5ª rodada, 11/12, Passos 11–12):** o candidato de menor Brier na
validação foi a média de 24h calibrada (0,200, a única abaixo da referência de 0,234). No
teste: Brier 0,11 (skill +0,35) contra 0,11 (+0,33) do Random Forest; 1,8 aviso falso por mês
contra 3,2; faixa baixa 10%, média 59%, alta 90% (80–96%). A logística enxuta com 5 variáveis
foi pior que as duas (Passo 11a).

**Random Forest enxuto (15/12, Passo 16):** com 8 variáveis, teve Brier de 0,193 na validação
contra 0,198 da proximidade, mas 2,4 avisos falsos por mês (avisando na faixa alta) contra 1,8.
Não passou na regra fixada para adotá-lo; **a equipe o escolheu mesmo assim, pelo requisito de
ML do desafio**. No teste, os dois empatam: 5 de 21 avisos confirmados contra 4 de 21. A
proximidade continua como comparação.

**Camada de dispersão (14/12, Passo 13a):** nos dados reais, desfavorável em 37,6% das horas com
previsão. Comparada ao clima observado, pega 65% das horas desfavoráveis, e 37% das que ela marca
se confirmam.

**Internações respiratórias (16/12, Passo 17, DATASUS):** **inconclusivo**. Razão de taxas entre
risco alto e baixo de 0,96 (intervalo de 90%: 0,83 a 1,11), com regras registradas antes de baixar
os dados (`PROTOCOLO_SAUDE.md`). Só um aumento de uns 25% ou mais seria bem detectado.

**Critérios para dizer que o ML vale a pena** (combinados antes de ver o teste):

1. Brier skill > 0 e Brier menor que o da regra de proximidade calibrada;
2. faixas bem separadas: "alta" acerta muito mais que "baixa";
3. avisos falsos por mês no máximo iguais aos da regra.

**Teste de fumaça (dados sintéticos, 14/12/2026):** só prova que o código funciona de ponta a
ponta. O mundo sintético foi construído para ter sinal; os números não valem para os dados
reais. Random Forest com Brier skill +0,78 contra −0,03 da regra; sem vazamento, inclusive na
dispersão prevista; risco de concentração nas horas do app: baixo 58%, alto 25%, moderado 18%.

**Como os avisos são contados (desde 11/12):** os inícios do teste são contados pelo estado
**real** (média de 24h sem o atraso do ONS). Até 04/12 eram contados pelo estado conhecido,
que só vira crítico 48h depois do início de verdade; isso deslocava cada evento 48h para a
frente e podia inflar avisos confirmados e antecedência. O `train.py` também informa
`positivos_ja_criticos_pct`: a fração das horas "calmas" com alvo 1 em que o período já tinha
começado de verdade, mas o ONS ainda não tinha publicado (no fumaça, 44%).

**Histórico (V2.4, com o plano do ONS):** com o ONS em dia, o alerta de 24h do Random Forest
teve 69% de avisos confirmados e 0,9 falso/mês, contra 57% e 1,5 da regra simples. Com 48h de
atraso, os dois empataram (17/29 e 1,3 falso/mês). Detalhes no `README` da V2.4 e no
`CONTEXTO_EQUIPE.md`.

## Execução (uv)

```bash
uv sync
uv run python ingest.py                     # ONS: geração, carga, CMO
uv run python ingest_clima_hidro.py         # ONS: EAR, ENA + clima observado
uv run python ingest_previsao.py            # Open-Meteo: previsões já emitidas (2024+)
uv run python teste_vazamento_previsao.py   # deve imprimir "sem vazamento: OK"
uv run python features.py                   # dataset + cleaning_history.json
uv run python train.py                      # modelo, calibração, faixas (MLflow)
uv run streamlit run app.py                 # painel da UBS (ver APP.md)
uv run mlflow ui                            # http://127.0.0.1:5000
```

Com DVC: `dvc repro`. Antes de commitar: `uv run ruff check . && uv run ruff format .`.

Teste de fumaça (sem internet, ~2 min): `uv run python testes/teste_fumaca.py`.

Todos os parâmetros ficam no `config.py`. Não há variáveis de ambiente de cenário.

## Arquivos

| Arquivo | Papel |
|---|---|
| `config.py` | Fonte única de parâmetros (inclusive os da camada de dispersão) |
| `ingest.py` | Cliente CKAN do ONS, download com retentativas, manifesto com SHA-256 |
| `ingest_clima_hidro.py` | EAR/ENA + clima observado (Open-Meteo) |
| `ingest_previsao.py` | Previsões já emitidas (Open-Meteo Previous Runs), 3 polos; baixa de novo os meses sem alguma variável pedida |
| `features.py` | Limpeza, junção, atraso de 36h do ONS, atributos, dispersão prevista, estado, alvo, divisão treino/purga/teste |
| `teste_vazamento_previsao.py` | Confere que previsões ainda não publicadas não mudam os atributos nem a dispersão prevista |
| `train.py` | Random Forest, regressão logística e proximidade, todos calibrados e comparados por Brier na validação; produto fixo no `config.py` |
| `comparar_avisos.py`, `diagnostico_carvao.py` | Random Forest × proximidade na validação; exemplos novos de outras usinas a carvão |
| `calibracao.py` | `Calibrador` e faixas de confiança (usados pelo treino e pelo app) |
| `app.py`, `app_logica.py` | Painel Streamlit: risco de concentração = despacho × dispersão (ver `APP.md`) |
| `registrar_previsao.py` | Confere modelo × dados × metadados e grava a previsão atual na auditoria |
| `rotina_diaria.py` | Coleta, features, treino e registro, em ordem; para se a previsão for velha demais |
| `ingest_so2.py`, `preparar_so2.py` | SO₂ horário de Candiota (MonitorAr/MMA): coleta e preparo |
| `validar_so2.py`, `conferir_so2.py` | Validação externa: risco previsto × SO₂ medido, e checagens do resultado |
| `ingest_sih.py`, `validar_saude.py` | Validação de saúde: risco previsto × internações respiratórias (DATASUS), conforme o `PROTOCOLO_SAUDE.md` |
| `diagnostico_polos.py` | Usinas fósseis do RS e períodos críticos por polo (só imprime) |
| `testes/teste_fumaca.py` | Pipeline completo em dados sintéticos (roda na CI) |
| `dvc.yaml` | Coletar → features → treinar |
| `auditoria/previsoes.csv` | Previsões registradas antes do resultado (versionado) |
| `PASSO_A_PASSO.md` | Diário de construção da V3 |

## Garantias anti-vazamento

1. Grade horária contínua antes de qualquer lag (validada por `assert`).
2. Dados do ONS deslocados em 36h; séries diárias com mais 1 dia de defasagem.
3. Preenchimento só para frente e com limite; nenhum `bfill`.
4. Previsão do tempo, inclusive a dispersão prevista: só rodadas publicadas até t − 24h
   (`assert` + teste automático).
5. Limiar do período crítico calculado só no treino; purga de 168h entre treino e teste.
6. Modelo, janela de treino, calibração e limiar de aviso escolhidos só com o treino
   (validação walk-forward com calibração transferida entre dobras).
7. O estado real (`estado_critico_real`) fica no dataset só para contar eventos; está em
   `COLUNAS_FORA_DO_MODELO` e há `assert` no `features.py` e no `train.py`.
8. A camada de dispersão (`disp_prev_*`) não é atributo do modelo de despacho: está em
   `COLUNAS_FORA_DO_MODELO`, com `assert` no `features.py`.

## Limitações

- **Concentração não é medida pelo sistema:** o risco combina geração e uma regra de
  dispersão. Validação com o SO₂ da Estação Seival (MonitorAr, 435 dias): mediana do maior SO₂
  em 48h de 12,1 µg/m³ no risco alto, 4,6 no moderado e 2,1 no baixo, com o Random Forest enxuto
  (Passo 16b). Separando por ano, alto × baixo passa em 2025, mas não em 2024 (96 dias); alto ×
  moderado passa em 2024, mas não em 2025. O CAMS (qualidade do ar do Open-Meteo) foi
  avaliado e não serve como alvo: tem ~45 km de resolução, usa um inventário de emissões com
  médias mensais (não responde ao despacho real) e não tem arquivo de previsões já emitidas
  (Passo 13).
- **Efeito na saúde não demonstrado:** o cruzamento com internações foi inconclusivo (Passo 17), e
  casos leves atendidos na UBS não aparecem nessa base.
- **Dispersão é uma heurística:** vento fraco, amplitude térmica alta e noite indicam
  condições de inversão, mas não a comprovam.
- **Atraso do ONS:** com 36h de atraso, uma parte das horas "calmas" já está crítica de
  verdade. Nessas horas o alerta confirma um período que já começou, em vez de antecipá-lo.
- **Previsão do tempo só a partir de 2024:** antes disso o modelo treina sem ela.
- **Poucos eventos no teste:** um ou dois inícios a mais mudam as porcentagens.
- **Mudança de regime:** a geração fóssil do RS passou a operar alta a partir do fim de 2024.
- **Fim do período crítico não é previsto:** desmobilizar quando a média de 24h volta abaixo
  do limiar.
- **Revisões:** o ONS pode revisar dados já publicados.

## Governança (LGPD)

Só bases públicas (ONS, Open-Meteo e, para validação externa, MonitorAr e DATASUS SIH-SUS). Os
arquivos do DATASUS não têm nome, mas têm uma linha por internação: o `ingest_sih.py` os soma por
dia e apaga. Os totais diários não vão para o Git. O DATASUS fica fora do treino e serve só para
cruzar o risco com internações respiratórias (janela D+1 a D+3).
