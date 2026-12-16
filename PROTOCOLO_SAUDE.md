# Protocolo: risco de concentração × internações respiratórias (DATASUS)

**Situação:** proposta de 16/12/2026. Nenhuma internação foi consultada até aqui. O protocolo passa
a valer no commit feito **antes** de rodar o `ingest_sih.py`. Depois disso, nada muda.

**Pergunta:** de 1 a 3 dias depois de um dia de risco alto, há mais internações respiratórias pelo
SUS na região de Candiota do que depois de um dia de risco baixo?

## A confirmar pela equipe antes do commit

- [ ] **Municípios:** Aceguá, Bagé, Candiota, Hulha Negra, Pedras Altas e Pinheiro Machado. É uma
      proposta por proximidade; o levantamento da região coberta pelo alerta ainda está pendente.
- [ ] **Janela de 1 a 3 dias e doenças (CID-10 J):** revisar com um profissional de saúde.

## Regras

| Item | Regra | Por quê |
|---|---|---|
| Risco | O das 00h de cada dia D, pelas regras do app | Igual à validação com SO₂ |
| Desfecho | Internações com CID-10 J (respiratórias), somadas de D+1 a D+3 | Janela já prevista no projeto |
| Município | O de residência, não o do hospital | A exposição acontece onde a pessoa mora |
| Período | De 01/2024 até 3 meses antes do último arquivo | A dispersão começa em 2024; internações recentes ainda chegam aos arquivos |
| Excluídos | AIH tipo 5 (continuação) e número de AIH repetido | Não são internações novas |
| Comparação | Razão de taxas (RR), regressão de Poisson | O desfecho é uma contagem |
| Ajustes | Mês/ano, dia da semana, temperatura média de D−6 a D+3 | Inverno, gripe e fim de semana também mudam as internações |
| Incerteza | Intervalo de 90%, 1.000 sorteios de blocos de 28 dias | Surtos duram semanas; dias vizinhos se parecem |
| Mínimo de dados | 30 dias em cada grupo e 6 meses com risco alto e baixo | Abaixo disso, o resultado é "sem dados" |

**RR** é quantas vezes a taxa no risco alto é maior que no baixo. RR 1,10 = 10% mais internações.

## Critérios

1. **Principal:** RR alto × baixo com o intervalo inteiro acima de 1.
2. **Controle:** o mesmo cálculo com lesões (CID-10 S), que não deveriam mudar com a poluição. Se
   também subirem, o problema pode estar no método.

| Resultado | Quando | O que dizer |
|---|---|---|
| PASSOU | Critério 1 atendido e controle sem alta | Há associação. Não prova causa |
| SUSPEITO | O controle também sobe | Não usar o resultado; investigar |
| INCONCLUSIVO | O intervalo inclui 1 | Não deu para saber. Não prova ausência de efeito |
| NÃO PASSOU | O intervalo inteiro fica abaixo de 1 | Contrário ao esperado; relatar |
| SEM DADOS | Não atinge o mínimo | Relatar |

**Só descritivos (não decidem nada):** risco moderado × baixo, região sem Bagé, menores de 5 anos
e 60 anos ou mais. Com vários recortes, algum pode dar diferença por acaso.

O resultado é registrado no `PASSO_A_PASSO.md` qualquer que seja, sem ajustar parâmetros.

## Como rodar

```bash
git add PROTOCOLO_SAUDE.md ingest_sih.py validar_saude.py
git commit -m "protocolo: risco x internações, antes de ver os dados"
uv run --with datasus-dbc python ingest_sih.py
uv run python validar_saude.py
```

O `ingest_sih.py` confere os códigos dos municípios com o IBGE e para se algum não bater. Antes do
segundo script, olhe as internações por mês que ele imprime: um mês quase vazio indica arquivo
com problema. O resultado fica em `artifacts/validacao_saude.json`.

## LGPD

Os arquivos do SIH não têm nome, mas têm uma linha por internação. O script os guarda numa pasta
temporária, soma por dia e apaga. O total diário vai para `data/raw/sih/`, que o `.gitignore` já
exclui: **não versionar**, porque em município pequeno um dia pode ter uma única internação.

## Limites

- **Associação, não causa.** Um surto de gripe que coincida com dias de risco alto engana o método.
- **Só internações pelo SUS.** Atendimentos na UBS e na rede privada não aparecem.
- **Bagé pesa muito:** é de longe o município mais populoso da lista e não fica ao lado das usinas.
  Isso pode diluir o efeito; por isso há o recorte sem Bagé.
- **Risco recalculado, não ao vivo:** o modelo foi treinado com parte desse período. As internações
  não entraram no treino.
- **Frio e inversão andam juntos.** O ajuste por temperatura reduz essa confusão, mas não a elimina.
- **Maio de 2024:** as enchentes no RS podem ter alterado as internações. O mês fica na análise.

## Testes feitos (16/12/2026, só dados inventados)

- **Sem efeito nenhum**, o método deu "passou" no critério 1 em 6% a 8% de 600 simulações por
  cenário. O ideal seria 5%; um resultado no limite merece cautela.
- **Com um efeito inventado**, o caminho completo (ler arquivos .dbc, somar, cruzar) o encontrou,
  e a soma bateu com o esperado.
- **Alcance:** com cerca de 3 internações por dia (valor suposto), só efeitos de uns 15% para cima
  seriam bem detectados. O script calcula esse limite com os dados reais.
- **Não testado:** o download do DATASUS, a conferência com o IBGE e a ligação com o modelo real.
  No teste, o risco veio de uma versão simulada.
