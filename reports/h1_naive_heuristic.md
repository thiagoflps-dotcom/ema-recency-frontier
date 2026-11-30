# Fronteira × heurísticas ingênuas (PÓS-HOC, não pré-registrado; só treino), 2026-11-30

| Dataset | Observado | Fronteira | obs/front. | Ingênua r₁ bruto | obs/ing. | Ingênua r₁ corrigido | obs/ing.c |
|---|---|---|---|---|---|---|---|
| Kuczynski | 0,069 | 0,048 | 1,44 | 0,025 | 2,76 | 0,039 | 1,77 |
| Rowland | 0,092 | 0,077 | 1,19 | 0,069 | 1,33 | 0,078 | 1,17 |
| Beck | 0,033 | 0,037 | 0,89 | 0,016 | 2,08 | 0,030 | 1,10 |
| média de \|ln(obs/prev)\| | | | **0,22** | | 0,68 | | 0,28 |

Ingênua: G = −½ln(1−r₁²), com r₁ = autocorrelação lag-1 intrapessoa agregada. "Corrigido" usa as autocovariâncias com correção do viés de demeaning, as mesmas que alimentam a fronteira.

Leitura:
- **Fato:** a fronteira teve o menor erro médio. A heurística bruta subestima o ganho 2–3× em dois dos três datasets.
- **Fato:** a heurística corrigida fica perto, e a vantagem da fronteira sobre ela é pequena (0,22 contra 0,28; só 3 pontos, sem IC).
- **Inferência:** boa parte da precisão vem da correção do viés de demeaning. A separação a/R contribui pouco para a *previsão* agregada. Ela vale mais para o *desenho*: só a decomposição prevê o efeito de mudar itens e carga, isto é, R ou κ, coisa que r₁ sozinho não faz.
- **Para o manuscrito:** reportar a comparação de forma honesta e posicionar a contribuição como ferramenta de desenho, não como melhor preditor do ganho.
