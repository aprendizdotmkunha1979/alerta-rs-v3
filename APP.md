# Aplicativo (Streamlit) — Painel de alerta para as UBSs (V3)

O app avisa a UBS sobre a **possibilidade de concentração de poluentes perto do solo** nas
próximas 48h. Ele combina o **despacho** das usinas a carvão de Candiota (modelo) com a
**dispersão prevista** pela previsão do tempo (Passo 13).

O app lê direto o produto do treino, `models/modelo_alerta.joblib`. Não há mais etapa de
preparação (`preparar_app.py` e `app_data/` saíram).

| Página | O que mostra |
|---|---|
| **Previsão atual** (inicial) | A hora mais recente com dados: **risco de concentração** (alto / moderado / baixo), **dispersão prevista** com as horas desfavoráveis, ações para a UBS e, em seguida, o cartão do despacho: alerta de início em até **48h**, probabilidade calibrada, **faixa de confiança** e acerto histórico da faixa |
| Simulação (histórico) | Qualquer hora do teste ou recente, com o que se sabia naquele momento |
| Linha do tempo | Faixa de risco hora a hora; avisos emitidos, confirmados, falsos e em aberto, com a dispersão prevista de cada aviso e a probabilidade hora a hora |
| Auditoria | Previsões registradas antes do resultado e conferidas depois (com risco e dispersão desde 14/12), inclusive o acerto por faixa |
| Sobre o modelo | Objetivo, **camada de dispersão** (regra e concordância com o clima observado), faixas, resultado no teste contra a comparação, critérios, variáveis e limitações |

## Rodar

```bash
uv run python features.py
uv run python train.py
uv run streamlit run app.py        # http://localhost:8501
```

O app precisa de:

| Arquivo | Vem de |
|---|---|
| `models/modelo_alerta.joblib` | `train.py`: modelo, calibrador, atributos, limiar de aviso e faixas com acerto no teste |
| `models/alerta_metadata.json` | `train.py`: métricas do teste (produto e comparação) |
| `data/processed/dataset_rs_alerta.csv` e `cleaning_history.json` | `features.py` (inclui as colunas `disp_prev_*` e a concordância da dispersão) |
| `data/processed/horas_recentes.csv` | `features.py`: horas sem futuro conhecido (previsão atual) |
| `artifacts/comparativo.csv`, `artifacts/confiabilidade_teste.png` | `train.py` (opcionais: aparecem em *Sobre o modelo* se existirem) |

Se faltar algum obrigatório, o app diz qual e o que rodar. Quando o pipeline roda de novo,
o app percebe pela data dos arquivos e recalcula sozinho (não precisa reiniciar).

## O que o painel mostra

**Cartão principal: risco de concentração de poluentes (próximas 48h)**

| Risco | Quando |
|---|---|
| 🔴 Alto | Período crítico em curso ou alerta de início **e** dispersão prevista desfavorável |
| 🟠 Moderado | Período crítico em curso ou alerta de início, com dispersão favorável ou sem previsão |
| 🟢 Baixo | Sem período crítico nem alerta de início |

**Dispersão prevista:**

- **Hora desfavorável:** previsão, para Candiota, de vento a 10 m < 9 km/h, amplitude térmica
  de 24h > 10 °C e noite (20h–08h), as três condições juntas.
- **Desfavorável:** ≥ 6 horas desfavoráveis nas próximas 24h ou entre 24h e 48h.
- **Sem previsão:** não há previsão do tempo para a hora mostrada (antes de 2024, ou falha
  na coleta).

O cartão mostra as horas desfavoráveis previstas em cada janela. As ações sugeridas à UBS
dependem do risco.

**Cartão secundário: despacho de Candiota (modelo)**

| Nível | Quando |
|---|---|
| 🔴 Período crítico em curso | Pelo último dado do ONS, a média de 24h está acima do limiar |
| 🟠 Alerta de início em até 48h | Hora calma e probabilidade calibrada ≥ limiar de aviso (escolhido por F1 só no treino) |
| 🟢 Sem alerta | Hora calma e probabilidade abaixo do limiar |

Em hora calma, o cartão mostra também o **índice de confiança** (faixa baixa < 30%,
média 30–60%, alta ≥ 60%) e a frase com o **acerto medido da faixa no teste**, por
exemplo: "Nos testes, quando o índice foi ALTA, o período crítico começou em até 48h em
X% das vezes". É esse número, e não a probabilidade bruta, que a UBS deve usar (no teste
de fumaça a faixa média previu ~46% e aconteceu 29%).

O app avisa quando:

- os dados mais recentes têm mais de 24h (a janela da previsão já está passando);
- a previsão do tempo não está disponível para a hora mostrada;
- **o modelo e os dados não batem com o treino** (ver Garantias).

## Auditar se o modelo está acertando

1. **No passado (período de teste):** páginas *Linha do tempo* e *Sobre o modelo*.
2. **Daqui para a frente:** `registrar_previsao.py` grava a previsão atual em
   `auditoria/previsoes.csv` **antes** de o resultado existir: hora dos dados, janela, nível,
   probabilidade, faixa, modelo e hash do modelo e, desde 14/12, risco de concentração,
   dispersão prevista e horas desfavoráveis. Quando o ONS publica a janela, a página
   *Auditoria* confere: ✅ acerto, ❌ falso alarme, ❌ não avisou ou ⏳ aguardando, e compara
   o acerto por faixa com o do teste.

A auditoria confere o **despacho**. A concentração não é medida pelo sistema; para validar a
camada de dispersão, cruzar os dias de risco alto com os relatórios de SO₂ das estações de
Candiota (IBAMA).

Rotina diária (de preferência à noite):

```bash
uv run python ingest.py && uv run python ingest_clima_hidro.py && uv run python ingest_previsao.py
uv run python features.py && uv run python train.py
uv run python registrar_previsao.py
git add auditoria/previsoes.csv && git commit -m "auditoria: previsão de $(date +%d/%m)"
```

O commit diário é a prova: o horário dele mostra que a previsão foi feita antes do
resultado. O `features.py` com dados novos move a divisão treino/teste, por isso o modelo é
retreinado junto. A coluna *Modelo* da auditoria mostra qual versão fez cada previsão.

**Formato do `auditoria/previsoes.csv`:**

- Um arquivo da V3 com as colunas de até 11/12 ganha sozinho as 4 colunas novas, vazias nas
  linhas antigas. Nenhum valor já registrado muda.
- O arquivo da V2.4 tem outras colunas: o script para e pede para renomear o arquivo antigo
  (ex.: `previsoes_v2.csv`) antes de começar o registro da V3.

## Arquivos

| Arquivo | Papel |
|---|---|
| `app.py` | Interface (Streamlit) |
| `app_logica.py` | Regras sem Streamlit: abre o joblib, prevê as horas, níveis, faixas, **dispersão e risco de concentração**, avisos, conferência com o treino, auditoria |
| `calibracao.py` | `Calibrador` e faixas, usados pelo `train.py` e pelo app |
| `registrar_previsao.py` | Confere modelo × dados × metadados e registra a previsão atual na auditoria |
| `auditoria/previsoes.csv` | Registro das previsões (versionar no Git) |

**Por que `calibracao.py`:** o `train.py` roda como script; uma classe definida dentro dele
é salva no joblib como `__main__.Calibrador`, que nenhum outro programa consegue abrir. Em
módulo próprio, o joblib aponta para `calibracao.Calibrador`. O app ainda abre joblibs
antigos (gerados antes dessa mudança).

## Garantias

- **Nada do app escolhe modelo, limiar ou faixa:** tudo vem do `train.py`. Os parâmetros da
  dispersão vêm do `config.py`.
- O app e o `registrar_previsao.py` **recalculam o Brier do teste** com o joblib e o
  dataset atuais e comparam com o `alerta_metadata.json`, junto com o nome do modelo e o
  limiar em MWmed. Se não baterem (dataset regerado sem retreinar, por exemplo), o app
  mostra um aviso em todas as páginas e o script para (`--forcar` registra mesmo assim).
- O joblib é recusado se foi treinado com outro horizonte ou outro atraso do ONS que o
  `config.py` atual.
- O teste de fumaça (`testes/teste_fumaca.py`) também abre o joblib como o app faz e
  confere esse Brier, a regra do risco de concentração e a migração da auditoria, então a CI
  pega qualquer quebra entre o treino e o app.

## Publicar no Streamlit Community Cloud

O app precisa do joblib e dos CSVs de `data/processed/`, que estão no `.gitignore`. A equipe
precisa decidir entre versionar esses arquivos (só séries agregadas públicas, sem dado
pessoal) ou rodar o app só localmente na apresentação.
