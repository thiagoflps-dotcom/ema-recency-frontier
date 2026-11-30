# H1 canônico (M6 da especificação): observação instantânea × janela recente. Sintético

**Execução:** 2026-11-29, `python -m dynpsy.experiments.h1_regimes reports/h1_regimes 4`, código no commit `a310ab1` (branch `exp/h1-synthetic-regimes`, base `main` 48d18e1). Status `completed`, 13/13 células. Config congelada em `config.json` (sementes: treino 7 100 000+i, teste 7 200 000+i, embaralhamento 7 300 000, bootstrap 7 400 000; 200 trajetórias de treino e 200 de teste por célula; 120 dias; origens 21..120−h). Ambiente em `environment.txt`.

**Métrica:** log-loss média de y_{t+h} observado (5 canais ordinais, 5 categorias), por trajetória de teste. Δ = LL(inst) − LL(alternativa); Δ > 0 = a janela prevê melhor. IC 95% bootstrap por trajetória.

## Controles (validade do desenho)

| Regime | Esperado | Resultado (h=1) | OK? |
|---|---|---|---|
| R0 estado verdadeiro visível | sem ganho | melhor Δ = −0,0001; janelas longas pioram (custo de capacidade) | sim |
| R1 estados i.i.d. | sem ganho | Δ ≤ +0,0001 em todos | sim |
| R4 AR(2) oscilatório (controle positivo) | ganho, dependente da ordem | win3 +0,0049 [+0,0042; +0,0055]; janela ordenada − embaralhada +0,022; média da janela piora | sim |

Nota: um primeiro controle positivo (momento γ=0,6 sobre SYN-001) não teve poder no piloto e foi substituído pelo AR(2) **antes** da campanha.

## Teste central R2 (SYN-001, bateria ordinal 5D, MCAR)

Melhor alternativa em todas as 9 células: média da janela de 21 dias (`mean21`), com IC excluindo zero em todas.

| Ruído de processo (std) | MCAR 0% | MCAR 10% | MCAR 30% |
|---|---|---|---|
| 0,01 | +0,0067 | +0,0067 | +0,0062 |
| 0,03 | +0,0060 | +0,0061 | +0,0055 |
| 0,06 | +0,0035 | +0,0036 | +0,0033 |

(Δ de `mean21` em h=1; h=7 praticamente igual.)

- **A ordem temporal não importa em R2:** janela ordenada − embaralhada ≈ 0 em todas as células (|Δ| ≤ 0,0007). O ganho vem de **promediar observações ruidosas do mesmo nível latente**, não de explorar a dinâmica.
- O ganho cai com o ruído de processo (estado se move mais, observações antigas valem menos) e pouco com a ausência.
- R3 (persistência reduzida à metade): sem ganho (mean7 +0,0003 em h=7; janelas completas pioram).

## Tamanho do efeito

O ganho absoluto é pequeno porque o próprio alvo é ruidoso: mesmo conhecendo o estado verdadeiro (R0), a log-loss é 1,409, contra 1,423 com só y_t (R2, ruído 0,03, MCAR 10%). A janela `mean21` recupera 0,0061 dessa diferença de 0,014, isto é, **cerca de 44% da informação recuperável** sobre o alvo.

## Leitura (classificação)

- **Fato da simulação:** sob observação parcial e ruidosa de um sistema persistente, a história recente melhora a previsão; o mecanismo é filtragem de ruído de medida (média), não memória dinâmica; sob baixa persistência o ganho desaparece.
- **Inferência metodológica:** em dados reais, o comparador relevante para "janela" é uma média/EWMA do nível, não uma regressão sobre lags; uma vantagem de modelos com estrutura temporal sobre médias exige dinâmica além de AR(1) persistente. Isso é compatível com B2 (AR diagonal) ter vencido no estudo Fisher–Geschwind.
- **Hipótese de trabalho:** em ESM diário (ex.: `0039_kuczynski`, persistência mediana a ≈ 0,20), o ganho de janela deve ser menor que aqui.
- **Limitações:** um único gerador (SYN-001, não calibrado); preditores populacionais (pooled), não idiográficos; leitura ordinal com carga 4,0 fixa; D05 OPEN (resultado condicional à grade de ruído); nenhum alvo latente avaliado.
