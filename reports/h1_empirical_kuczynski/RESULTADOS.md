# H1 empírico — Kuczynski (openESM 0039), alvo `depressed` (2026-11-29)

Pré-registro: `prediction.json` commitado (1cfd530) antes de qualquer escore no teste.
Código: `src/dynpsy/experiments/h1_empirical_kuczynski.py`; testes `tests/unit/test_h1_empirical_kuczynski.py`.

## Desenho (congelado)
- Grade diária por pessoa; 7 pares (id,date) duplicados descartados; split cronológico 60/20/20.
- Elegíveis: ≥40 dias, ≥20 pares no treino, ≥10 no teste → **244 pessoas** (nota exploratória anterior: 270; diferença de critério de grade/split, não investigada).
- Só treino: autocovariâncias intra-pessoa agregadas, com correção do viés de demeaning → ARMA(1,1): a=0,70; s_w²=1,13; R=1,76; prior de nível μ=2,55, S_b=3,01. Missing no teste: 5,3%.
- Previsão da fronteira escalar (Gaussiana, nível conhecido): G = ½ln[(s_w²+R)/(a²P+q+R)].
- Modelos com parâmetros fixos: A = filtro bayesiano só de nível; B = Kalman AR(1)+nível desconhecido; referência cummean.
- Regra: consistente se |obs−pred| ≤ max(1e-3, 50%·pred); relevante se IC95 inferior > 1e-3.

## Resultados (fato empírico; nats/previsão, média por pessoa, bootstrap por pessoa)
| contraste | média | IC95 |
|---|---|---|
| **previsto B−A** | **0,048** | [0,034; 0,069] |
| **observado B−A (Gaussiano)** | **0,069** | [0,051; 0,088] |
| observado B−A (discretizado 0–10) | 0,063 | [0,044; 0,083] |
| nível bayesiano − cummean | −0,0002 | [−0,0012; 0,0008] |

Veredito pré-especificado: **consistente** (diferença 0,021 ≤ tolerância 0,024) e **relevante** (previsto e observado). Observado/previsto = 1,45.

Estratos por a individual (descritivo; a individual ruidoso e enviesado para baixo em séries curtas):
T1 (a≤0,09): obs 0,055 [0,029; 0,086], previsão inválida (a agregado do estrato <0);
T2: obs 0,061 [0,029; 0,095], prev 0,030; T3: obs 0,092 [0,056; 0,129], prev 0,134.

## Leitura
- Fato: neste conjunto, a história recente (Kalman AR(1)) supera o nível estável em ~0,07 nats/dia, e a fórmula da fronteira estimada só no treino acertou ordem de grandeza e classe.
- Inferência: diferente da bateria ordinal sintética (abaixo do limiar), aqui SNR = s_w²/R ≈ 0,64 com a=0,70 coloca o item 0–10 bem acima do limiar.
- Hipótese (não testada): a=0,70 agregado contra mediana individual ~0,2 sugere que parte do componente "AR" é deriva lenta / não estacionariedade (período COVID). O ganho seria então de rastrear nível local, não dinâmica AR pura. Discriminar exige modelo de nível local (random walk) — análise nova, não pré-registrada.
- Limitações: um único item por domínio; depressed tratado isoladamente (anhedonia não fundida); 244≠270 elegíveis; estratos com previsão instável.
