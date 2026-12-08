# Pré-registro — H2: frequência de amostragem e escalas temporais na previsão EMA

Status: VERSÃO FINAL v4, aprovada pelo Thiago em 30/11/2026 (condicionada ao GO final do GPT, obtido). Nenhum desfecho dos Testes A/B foi calculado até o commit de registro.
Repositório: thiagoflps-dotcom/h1-ema-recency-frontier, branch claude/project-thread-2ed3te.
Previsões congeladas: commit a764ee8 (reports/h2_hasselhorn/prediction.json, sha256 2b592e35…8d4f) e
matriz cruzada no commit a1b0ea6 (prediction_cross.json). Código: src/dynpsy/experiments/h2_hasselhorn.py (estágio de escore com contrastes: commit 331c510).
Dados: openESM 0024_hasselhorn_ts.tsv (Zenodo 22953032; sha256 bd2b5ec0…8e68; CC BY-NC 4.0).

## 1. Pergunta
Um modelo calibrado a 9 prompts/dia prevê, antes de ver os dados, o ganho preditivo um passo à frente da
recência (filtro de Kalman) sobre a média pessoal a 3 prompts/dia? Qual estrutura temporal (AR por slot,
AR em tempo de relógio, dois componentes, dois componentes + deriva) sustenta essa previsão?

## 2. Dados e desenho
Hasselhorn, Ottenstein & Lischetzke (2022), Estudo 1: crossover randomizado, 7 dias a 3/dia e 7 dias a
9/dia; os 3 prompts de 3/dia ocorrem nos horários de Q1/Q5/Q9 de 9/dia, com os mesmos formulários.
Desfecho momentâneo: valência MDBF = média de good, well, pleased, happy (1–7; exige os 4 itens).
Posição do prompt: ordem das linhas no dia; dias com contagem ≠ 3 ou 9 linhas são descartados inteiros
(openESM: sem timestamp/bipe). Validado pelo formulário (Form_3MZP em Q1/Q5, Form_abends em Q9).
Grade comum de 9 slots/dia; a noite = 1 + τ slots (τ estimado).

## 3. Já feito antes do registro (transparência)
- Exploratório no Rowland 0006 (dados já usados no artigo 1): commits ba60c00, 2394241, 51e63d7.
- Estrutura do arquivo 0024 (contagens de linhas, formulários, taxas de missing) inspecionada.
- Estágio de previsão: ajuste por ML SOMENTE na semana 9/dia das 128 pessoas de calibração (split 50/50
  estratificado pela ordem, semente 20261210); máscaras de missing dos alvos usadas na simulação.
- Não foram calculados: autocorrelações ou escores na semana 9/dia das pessoas de validação nem na
  semana 3/dia de ninguém.

## 4. Modelos, comparador e escore
Geradores: ar1slot (modelo do artigo 1), ar1clock, twoscale, twoscale_drift (parâmetros congelados).
Comparador A: nível pessoal bayesiano estático + ruído branco (μ, Sb, g0 por ML na calibração), comum.
Escore: log-score gaussiano um passo à frente, após 2 dias de burn-in; ganho por pessoa = média
(KF − A); pessoas com ≥ 5 pontos escorados. Ganho populacional = média entre pessoas; IC95 por
bootstrap de pessoas (2.000).
Teste A (amostragem pura): semana 9/dia das 125 pessoas de validação, subamostrada em Q1/Q5/Q9.
Teste B (frequência real): semana 3/dia de 255 pessoas elegíveis (inclui calibração; semana nunca usada).

## 5. Previsões congeladas (nats/prompt)
| Filtro | Teste A prev [IC param.] | Teste B prev [IC param.] |
|---|---|---|
| ar1slot | 0,063 [0,045; 0,092] | 0,062 [0,045; 0,092] |
| ar1clock | 0,042 [0,026; 0,060] | 0,042 [0,026; 0,059] |
| twoscale | 0,049 [0,028; 0,070] | 0,049 [0,027; 0,071] |
| twoscale_drift | 0,050 [0,031; 0,070] | 0,050 [0,029; 0,067] |

Matriz cruzada (prediction_cross.json): se os dados seguem twoscale/twoscale_drift, o filtro ar1slot deve
render ~0,027–0,028 (Teste A) e a ordem dos ganhos observados deve ser twoscale(_drift) > ar1clock > ar1slot;
se seguem ar1slot, a ordem se inverte (ar1slot 0,063 > ar1clock 0,051 > twoscale 0,043).

## 6. Hipóteses e critérios (revisados após parecer do GPT, 30/11)
Contrastes pareados por participante, Teste A (125 pessoas de validação), bootstrap de pessoas (2.000),
limite inferior unilateral de 95%:
- **P1 (primária):** D2 = G_ar1clock − G_ar1slot > 0 E G_ar1clock > 0 (filtro de relógio supera o nível).
  A segunda condição foi acrescentada após teste com dados falsos aleatórios: sem ela, P1 passava sem
  nenhuma dinâmica (o filtro por slot perde mais que o de relógio).
- **P2 (secundária confirmatória):** D1 = G_twoscale_drift − G_ar1clock > 0. Candidato fixo (twoscale_drift);
  twoscale entra só como sensibilidade. Teste de interseção-união: "multiescala suportada" = P1 e P2. P2 só é interpretado se P1 passar
  (sob o nulo sem dinâmica, P2 isolado passa em 10%; a conjunção, em 0%).
- **Checagem preditiva (não decisória):** ganho observado de cada filtro dentro do intervalo preditivo
  95% congelado (incerteza de parâmetros) e regra do artigo 1 (|obs − prev| ≤ max(0,001; 0,5·prev)),
  reportada para continuidade.
- **Exploratórias:** twoscale_drift vs twoscale (deriva específica); diferença A vs B.
- **Teste B:** semana 3/dia das 139 pessoas elegíveis fora da calibração = análise secundária principal (mesmos P1/P2);
  255 pessoas = suplementar (inclui pessoas da calibração, cuja semana 3/dia nunca foi usada).
  Diferenças A vs B descritas, sem atribuição causal a reatividade.
- Nota: 253 = 128 + 125 pessoas com ≥ 20 obs na semana 9/dia (split); 255 = elegíveis à semana 3/dia
  entre os 316 (critério ≥ 5 pontos escorados), conjuntos diferentes.

**Características operacionais simuladas antes de abrir os desfechos** (commit
operating_characteristics.json; 200 réplicas por gerador; máscaras reais do Teste A):

| Gerador verdadeiro | P(P1) | P(P2) | P(P1 e P2) |
|---|---|---|---|
| Nulo: só nível pessoal + ruído | 0,00 | 0,11 | 0,00 |
| AR por slot (artigo 1) | 0,00 | 0,00 | 0,00 |
| AR relógio | 0,92 | 0,00 | 0,00 |
| AR relógio heterogêneo entre pessoas | 0,30 | 0,01 | 0,005 |
| Dois componentes | 0,96 | 0,59 | 0,56 |
| Dois componentes + deriva | 0,94 | 0,66 | 0,62 |
| AR relógio + deriva (um componente; pedido pelo GPT) | 0,99 | 0,43 | 0,42 |

Leitura: P1 tem potência alta e não dá falso positivo sob o modelo do artigo 1. A conjunção P1 e P2 é específica
(≤ 0,5% de falsa atribuição de multiescala sob nulo, AR relógio ou AR heterogêneo), mas tem potência modesta
(~0,6). Um P2 negativo não refuta a multiescala; só não a confirma (inconclusivo).
**Escopo de P2 (restrição registrada):** sob AR relógio + deriva, P1∧P2 passa em 42%. Logo P2 confirma
apenas "estrutura mais lenta que o AR de relógio único (segundo componente e/ou deriva do nível)", não
dois componentes autorregressivos. A atribuição a dois componentes fica exploratória (twoscale_drift vs
ar1clock_drift não é contraste confirmatório). População analisada: dias completos (contagem de linhas =
agendada); sem generalização para missingness informativa.

## 7. Limitações conhecidas
7 dias/condição: nível pessoal e componente lento não são separáveis (na calibração Sb→0 nos modelos de
dois componentes); a deriva é fracamente identificada (ΔAIC < 1). Previsões são populacionais.
Na validação por simulação, ar1clock e twoscale dão ganhos próximos (≈0,042 vs 0,049): a compatibilidade
previsto×observado isolada não discrimina; a discriminação principal é slot vs relógio (P1).
Escala 1–7 tratada como contínua (aproximação). Sem horários reais: espaçamento nominal.
Mesmo que twoscale_drift vença, isso mostra superioridade preditiva da representação, não a existência de
dois estados intrapessoais nem de uma deriva independente (Sb→0 e ΔAIC<1 sinalizam identificabilidade fraca).
Ordem das linhas como proxy temporal: validada pelos formulários, não provada; checar no OSF original se possível.
Desvios serão reportados como tal.

## 8. Plano de publicação
Preprint gratuito (PsyArXiv) + periódico diamond OA (Meta-Psychology). Registro: OSF/Zenodo, sem taxas.
