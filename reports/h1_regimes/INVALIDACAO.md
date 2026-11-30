# Nota de invalidação interpretativa (29/11/2026)

Os números desta pasta (commit a80d141) estão preservados e corretos como execução. Uma revisão adversarial encontrou um problema na interpretação.

**Causa.** Em cada trajetória, u e c eram sorteados uma vez e ficavam constantes, o que dava a cada trajetória um ponto fixo próprio. O ganho da janela vinha de estimar esse nível individual. O R3 misturava menos persistência com menos heterogeneidade de nível.

**Afirmações inválidas:**
- "sem ganho em baixa persistência";
- "o ganho cai com o ruído" como efeito de dinâmica (na verdade acompanha o ICC);
- "cerca de 44%" (o valor correto é 42,4%);
- "|Δ| ≤ 0,0007" para ordenado × embaralhado (o máximo é 0,0010).

A interpretação válida está em `reports/h1_regimes_v2/RESULTADOS.md` (commit 2f21227).
