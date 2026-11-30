# H1 v2: persistência × heterogeneidade de nível (sintético)

Código: commit 2f21227 (`src/dynpsy/experiments/h1_regimes_v2.py`). Config, sementes, ambiente e log nesta pasta. Status: completed. A v1 (a80d141) foi preservada; ver `reports/h1_regimes/INVALIDACAO.md`.

**Desenho (congelado antes da execução).**
- Fatorial 2×2:
  - persistência alta (SYN-001) ou baixa (diagonal ×0,5);
  - nível individual (u, c sorteados por trajetória) ou fixo (u, c no ponto médio).
- Ruído de processo em 0,01, 0,03 e 0,06 (D05 OPEN). MCAR 10%.
- Pontos fixos e variância estacionária intratrajetória igualados entre as persistências. x₀ = x\*.
- Células oracle (estado verdadeiro como preditor) funcionam como teto.
- Comparadores: inst, mean7, mean21, win21, shuf21 (y_t mantido no lugar), EWMA α = 0,1 e 0,3, cummean (média de todo o histórico) e inst+cummean.
- Δ = LL(inst) − LL(x), em 10⁻³ nats. Δ > 0 significa que x prevê melhor. IC 95% por bootstrap pareado sobre 200 trajetórias de teste.

## Fatos da simulação

| Observação parcial, ruído 0,03, h = 1 | mean21 | cummean | EWMA 0,1 | recência além do nível¹ | ordem² |
|---|---|---|---|---|---|
| alta persist., nível individual | +8,3 [6,7; 9,9] | **+9,9** [8,2; 11,5] | +8,5 | −0,2 [−0,4; −0,04] | −0,4 [−1,3; 0,5] |
| baixa persist., nível individual | +8,1 [6,5; 9,8] | **+10,3** [8,6; 11,9] | +8,1 | −0,2 [−0,4; −0,05] | −0,6 [−1,5; 0,3] |
| alta persist., nível fixo | +0,1 [−0,1; 0,3] | −0,1 | +0,2 | −0,2 | −0,5 |
| baixa persist., nível fixo | +0,1 [−0,1; 0,3] | −0,1 | +0,1 | −0,2 | −0,2 |

¹ LL(cummean) − LL(inst+cummean): ganho de acrescentar y_t ao nível estimado. ² LL(shuf21) − LL(win21).

1. **O ganho principal do histórico vem do nível individual.**
   - Com nível individual, a média pessoal (cummean ou EWMA 0,1) é o melhor preditor nas 6 células parciais (+5,6 a +11,1).
   - Na célula de alta persistência com ruído 0,06, o EWMA 0,1 (+5,9) empata com o cummean (+5,6): a diferença é +0,32, com IC [−0,17; 0,84].
2. **Com nível fixo, os ganhos são ≈ 0 para ruído de 0,01 a 0,03.** Os ganhos não passam de +0,31, e a maioria dos ICs inclui zero.
3. **Exceção com ruído 0,06 e alta persistência.**
   - Aparece um pequeno ganho de recência: EWMA 0,3 com +0,93 [0,66; 1,22] e mean7 com +0,76 em h = 1, no nível fixo. No nível individual, inst+cummean fica +0,33 [0,06; 0,60] acima do cummean.
   - O mesmo ganho não aparece na baixa persistência (EWMA 0,3 com +0,02).
   - Isso bate com a previsão analítica feita antes, sem ver os resultados (`FRONTEIRA_ANALITICA_fable.md`): só F, com σ = 0,06, cruzaria o limiar.
   - Ressalva: com σ = 0,06, a truncagem impediu a igualação de variância, e a variância de F ficou cerca de 18% maior na baixa persistência. Então essa célula não isola a persistência de forma limpa.
   - Fora dessa célula, a recência não acrescenta nada ao nível. Os valores de −0,2 a −0,47 de inst+cummean contra cummean provavelmente são o custo de estimar 10 parâmetros extras, e não um efeito real (não foi testado).
   - A ordem temporal não acrescenta nada.
4. **O ganho cai com o ruído de processo** em paralelo com o ICC (cummean, nível individual, h = 1: +11,0 → +9,9 → +5,6; ICC ordinal de F: 0,098 → 0,092 → 0,063).
5. **Os controles com estado verdadeiro funcionam.** Com o estado verdadeiro como preditor, a recência importa: +3,4 a +3,6 na alta persistência e +0,9 a +1,0 na baixa, em h = 1. Médias pioram o preditor em h = 1 (−0,7 a −3,9), como esperado sob Markov.
6. **Gap recuperado.** Na célula parcial de alta persistência, nível individual e ruído 0,03, o cummean recupera cerca de 61% do gap até o teto com estado verdadeiro (9,9 de 16,3).

## Inferência metodológica

- Com a bateria ordinal registrada (carga 4,0, 5 categorias), as flutuações latentes intrapessoa (DP ≈ 0,02 a 0,13) ficam abaixo do que essa observação consegue resolver. Por isso, até σ = 0,03, o histórico serve quase só para estimar o intercepto individual.
- **O baseline correto é a média pessoal (cummean ou EWMA lento), não um modelo dinâmico.** Isso é coerente com o AR diagonal vencendo nos dados empíricos.
- Para a dinâmica latente ter valor preditivo, é preciso aumentar a razão entre a variância intrapessoa e o ruído de observação: mais itens por domínio, ou canais mais sensíveis e densos (por exemplo, actigrafia para o sono). Este é um argumento a favor da busca por dados EMA densos.

## Hipótese de trabalho

- Em dados reais, o ganho de modelos dinâmicos sobre a média pessoal deve crescer com a confiabilidade intrapessoa das medidas, e não com a persistência.

## Limitações

- Um único gerador, não calibrado, e uma única bateria.
- D05 OPEN.
- O bootstrap não inclui a variância do conjunto de treino.
- As sementes são compartilhadas de propósito entre células, para tornar os contrastes pareados.
- Os preditores são pooled (sem hierarquia).
- A igualação de variância é exata só antes da truncagem. Com σ = 0,06, a variância realizada de F ficou cerca de 18% maior na baixa persistência.
- O ICC não corrige a autocorrelação (viés pequeno, ligado à persistência).
- Não há contraste pareado entre alta e baixa persistência.
- A atribuição "porque o ICC cai" não foi testada.
