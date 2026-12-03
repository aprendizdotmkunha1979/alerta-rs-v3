# Alerta de Início de Período Crítico Termelétrico (RS) — V3

CBL RIA 26. Avisa as UBSs do Rio Grande do Sul, com até 48h de antecedência, de que a
geração termelétrica fóssil do estado (Candiota, Pampa Sul, Canoas, Uruguaiana) deve entrar
num **período crítico**, com um **índice de confiança** da previsão.

O sistema prevê geração fóssil em MWmed, que serve como sinal operacional das emissões.
Ele **não** prevê a concentração de poluentes nem crises clínicas.

- **Dia crítico:** a média da geração fóssil do RS nas últimas 24h está acima do limiar
  (percentil 75 do treino).
- **Pergunta:** está calmo agora; o período crítico vai começar nas próximas 48h?
- **Resposta:**
  - probabilidade calibrada (Random Forest);
  - faixa de confiança: baixa, média ou alta;
  - taxa de acerto histórica da faixa no teste.

O histórico de construção desta versão, passo a passo, está em
[`PASSO_A_PASSO.md`](PASSO_A_PASSO.md).

## Execução

```bash
uv sync
uv run python ingest.py                     # ONS: geração, carga, CMO
uv run python ingest_clima_hidro.py         # ONS: EAR, ENA + clima observado
uv run python ingest_previsao.py            # previsão do tempo já emitida (2024+)
uv run python teste_vazamento_previsao.py   # deve imprimir "sem vazamento: OK"
uv run python features.py
uv run python train.py
uv run mlflow ui
```

Antes de cada commit: `uv run ruff check . && uv run ruff format .` (o pre-commit faz isso
sozinho depois de `uv run pre-commit install`).

**Como a equipe trabalha** (configuração da máquina, branches, pull requests, revisão e
regras do GitHub): ver [`CONTRIBUTING.md`](CONTRIBUTING.md).

## Regras da equipe

1. Os parâmetros ficam **só no `config.py`**.
2. **Nunca escolher nada olhando o teste:** modelo, janela, calibração e limiar de aviso
   são decididos na validação walk-forward, dentro do treino.
3. Compare sempre com a **regra de proximidade**. Modelo que não ganha dela não entra no
   produto.
4. **Checklist para qualquer variável nova:**
   - O valor já existiria no mundo real na hora t?
   - É calculado só com o passado?
   - O teste de vazamento passa?
5. Dados, modelos e `mlruns/` não vão para o Git (ver `.gitignore`).

## Governança (LGPD)

O projeto usa apenas bases públicas agregadas: ONS, Open-Meteo e DATASUS SIH-SUS agregado.
O DATASUS fica fora do treino e serve só para validação externa.
