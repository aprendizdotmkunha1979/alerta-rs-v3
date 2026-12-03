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
