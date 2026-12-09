# Reserva: grades e itens congelados (08/12/2026), antes do predict

Base: metadados do catálogo + estrutura dos arquivos (colunas, faixas de day/beep, contagem de respostas não ausentes por bipe). Nenhum valor de item foi olhado. Arquivos com md5 conferido contra o Zenodo (DATA_MANIFEST_reserve.json).

| id | grupo | item | grade | nota |
|---|---|---|---|---|
| 0004 | dartmouth | anxious | resposta consecutiva por `day` | 1/dia irregular; extrapolação, relatado à parte; só 10% das linhas têm o item, então provavelmente não haverá pessoas elegíveis |
| 0005 | dartmouth | depressed | resposta consecutiva por `day` | 3 vezes/semana; extrapolação, relatado à parte |
| 0037 | fisher | down | slot, B = 4 | 12 linhas com (id, dia, bipe) duplicado viram ausentes |
| 0045 | kullar | sad | slot, B = 5 | |
| 0053 | stevens | depressed | ordem por `counter` | sem day/beep; o `counter` numera todos os prompts, inclusive os perdidos (73% respondidos) |
| 0055 | lydonstaley | sad | slot, B = 6 | o bipe 7 é diário; o item nunca aparece nele (0/1491), então foi excluído |
| 0062 | neubauer | sad | slot, B = 5 | o bipe 6 é diário (`sad_daily` é outra coluna); o item nunca aparece nele (0/2318), então foi excluído |

O resto é idêntico ao desenvolvimento: elegibilidade, estimador, porta, 4b-ii nos parâmetros previstos (300 réplicas, semente 20261205 + 60.000.000 + réplica), H1 e H2 com limiares no percentil 5 da 4b-ii e H3-D não testável se todas as previsões ficarem acima de 1e-3. Dartmouth não entra em H1 e H2.

## Limiares da reserva (4b-ii, 300 réplicas, antes do score)
4 grupos confirmatórios estimáveis (fisher, kullar, lydonstaley, neubauer); stevens (0053) ficou fora pela porta; 0004 tem 0 pessoas elegíveis; Dartmouth 0005 é estimável e fica só para extrapolação. **H1: ≥ 3/4 consistentes (p5 = 0,75). H2: 4/4 relevantes (p5 = 1,0).** H3-D não testável (todas as previsões ≥ 1e-3).
