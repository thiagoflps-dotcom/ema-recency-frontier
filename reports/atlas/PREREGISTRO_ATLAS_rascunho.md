# Pré-registro (rascunho v3) — Atlas da fronteira de recência em EMA (openESM)

Status: RASCUNHO v3 (08/12/2026). Nada foi escorado; `predict` também não rodou. A etapa 4b-i (só máscaras reais, sem valores) está concluída e mudou o desenho (ver 4b e 4c). Dados de desenvolvimento baixados com md5 conferido contra o Zenodo (reports/atlas/DATA_MANIFEST_dev.json). A checagem estrutural olhou só n, dias, bipes e fração de respostas não ausentes, nunca valores (reports/atlas/structural_check_dev.json). Desenho congelado: commits 0ea57b0 e 3ec6e9b.

## 1. Pergunta
Onde o critério analítico do H1 (ganho previsto da recência sobre o nível pessoal, a partir de a, s_w² e R estimados em segmentos de treino) acerta e onde falha, em conjuntos independentes dos já usados (0039, 0006, 0060, 0024, 0033, 0010).

## 2. Conjuntos
Desenvolvimento (9 grupos após a saída do 0003; 13 datasets): 0001, 0008, 0011, 0012, 0032, 0042, 0043, 0044, 0052, 0058, 0059, 0063, 0071.
Saídas por regra, antes de olhar valores:
- 0003 Hawks: só 2 pessoas com ≥30 respostas (o catálogo dizia 30 pontos; a série real é ~25). Fica abaixo do mínimo de 40 pessoas elegíveis.
- 0031 Koval: cópia idêntica de 0012 (mesma sequência id+sad; checagem por hash). Mantém-se 0012.
Reserva (6 grupos, intocada até a etapa 6): 0004, 0005, 0037, 0045, 0053, 0055, 0062.

## 3. Grade temporal (fixada por dataset)
| id | grade | regra |
|---|---|---|
| 0001, 0008, 0012, 0052, 0058, 0059, 0063 | slot | i = (dia−1)·B + bipe−1; B = máximo de bipes/dia do desenho; slot sem resposta = ausente |
| 0042, 0043, 0044 | resposta consecutiva | ordem por begin_time_ema |
| 0032 | resposta consecutiva | ordem por counter |
| 0011, 0071 | resposta consecutiva | ordem do arquivo dentro da pessoa (sem hora; sinalizado) |
Na grade por resposta, a noite e os bipes perdidos contam como um passo, como no Beck (0060) do H1.

## 4. Estimador, modelos e escore
Idênticos ao H1 (src/dynpsy/experiments/h1_empirical_kuczynski.py, usado sem mudança na replicação 0006/0060):
- divisão cronológica por pessoa 60/20/20 (treino/validação/teste);
- momentos intrapessoais agregados no treino → a, s_w², R;
- ganho teórico exato (gaussiano, Riccati) → G_pred por dataset, com IC por bootstrap de pessoas;
- escore no teste: filtro de Kalman AR(1)+nível vs nível bayesiano; log-verossimilhança gaussiana (primária) e discretizada na escala do item (secundária); G_obs em nats/prompt, IC por bootstrap de pessoas (2000).
Elegibilidade por pessoa (comum a todos): ≥30 respostas válidas, ≥15 pares no treino, ≥5 pares no teste. Dataset entra se tiver ≥40 pessoas elegíveis.
Sementes: 20261205 + índice do dataset na lista acima.
Implementação: src/dynpsy/atlas/pipeline.py (grades, elegibilidade, escore vetorizado testado idêntico ao `forecasts` do H1). Detalhe da grade por slot: o índice começa no primeiro dia de cada pessoa ((dia − d0)·B + bipe − 1); slots duplicados viram ausentes (0001: 33; 0063: 27). Todos os 13 datasets têm ≥40 pessoas elegíveis (45 a 960).

## 4c. Porta de aplicabilidade (nova na v3; decidida só no treino)
Antes de qualquer escore, cada dataset passa por um bootstrap de pessoas (200) da predição congelada, nos momentos do treino. **Passa** se ≤10% das reamostras forem inadmissíveis e o percentil 97,5 de G_pred entre as admissíveis for ≤3× a mediana. Quem não passa é relatado como **"fronteira não estimável com este desenho"**: não conta como falha nem como sucesso. Um grupo entra nas hipóteses com os datasets que passam (ponderados por pessoas); sem nenhum, o grupo é não estimável. Código: `applicability_gate` (semente = semente do dataset). A fração de grupos estimáveis é desfecho primário do Atlas (segunda fronteira: onde os dados permitem estimar o ganho).

## 5. Hipóteses (v3)
Métrica por dataset/grupo: e = G_obs − G_pred em nats/prompt. Consistência: IC95 de G_obs contém G_pred, ou |e| ≤ 0,5·G_pred. Classe observada: relevante se LB95(G_obs) > 1e-3; nula se UB95 < 1e-3; senão inconclusiva. Classe prevista: relevante se G_pred ≥ 1e-3.
- **A (aplicabilidade, descritiva primária):** fração de grupos estimáveis (porta 4c), sempre com o denominador total.
- **Mínimo para interpretar:** H1, H2 e H3-D só são avaliados com ≥3 grupos estimáveis; abaixo disso, inconclusivos. Todo resultado é relatado com os dois denominadores (estimáveis e total de 9).
- **H1 (calibração, interpolação):** entre os grupos estimáveis, a fração consistente não fica abaixo do percentil 5 da mesma fração na simulação 4b-ii.
- **H2 (relevância):** entre os grupos estimáveis com G_pred ≥ 1e-3, a fração com classe observada relevante não fica abaixo do percentil 5 da simulação 4b-ii.
- **H3-D (discriminação; condicional):** entre grupos estimáveis e com classe observada decidida (relevante ou nula), a regra do critério acerta mais grupos que a melhor regra constante ("sempre" ou "nunca recência"), com nulo calibrado na 4b-ii (a regra constante é escolhida dentro de cada réplica). Se todas as classes previstas ou observadas caírem do mesmo lado, H3-D é **não testável** (nem falha nem sucesso). A 4b-i mostra que isso é o mais provável (ver 4b).
- **E0–E3:** como na v2 (associação G_pred×G_obs por permutação, descritiva; moderadores contínuos univariados; domínio; granularidade ≤5 categorias, exploratória).
Parâmetros inadmissíveis na estimativa pontual: o dataset não passa a porta (substitui a regra "falha informativa" da v2, que a 4b-i mostrou rejeitar o modelo verdadeiro).
**O que consistência não prova:** no controle positivo (30% da variância num AR lento), a consistência ficou em 0,82 e a cobertura do ganho escalar em 0,57. Consistência mede acerto preditivo, não especificação correta da dinâmica.

## 4b. Características operacionais (antes de escorar)
**4b-i (concluída, 08/12).** Pipeline inteiro (decomposição no treino → G_pred → escore no teste → bootstrap) sobre as máscaras reais dos 13 datasets, valores simulados. Cenários padronizados (sw2 + R = 1, Sb = 0,7): a ∈ {0,2; 0,5; 0,7} × fração de sinal s ∈ {0,15; 0,5}, mais controle positivo com AR lento (a = 0,98, 30% da variância). Código: src/dynpsy/atlas/oc_sim.py, oc_gate.py; registros e resumos em reports/atlas/oc_4b_i/ (500 réplicas) e oc_4b_i_gate/ (300 réplicas).
Fatos da simulação:
1. Sem porta (regra v2): com sinal baixo (s = 0,15 ou a = 0,2), 30–93% das réplicas inadmissíveis e cauda explosiva de G_pred (média 0,2–0,9 nats para ganho verdadeiro 0,003–0,008). A fração de grupos consistentes cai a 0,30–0,61 com o modelo verdadeiro. Com sinal alto (s = 0,5, a ≥ 0,5): 0,84–0,92.
2. Com porta: entre grupos estimáveis, consistência 0,89–0,98 e cobertura do ganho verdadeiro 0,93–0,97 em todos os cenários AR; percentil 95 de G_pred/G_verdadeiro ≤ 3,1. Grupos estimáveis por réplica (de 9): 0,3 (a = 0,2, s = 0,15); 2,7–3,3 (sinal baixo); 6,5–7,9 (sinal alto). vanwoerkom (0063, 45 pessoas) quase nunca passa (≤ 0,3).
3. H3-D: no mundo misto (metade dos grupos com G ≈ 4e-4, metade alto), sem porta, testável em 44% das réplicas e aí a regra do critério vence a constante em ~100%. Com porta, grupos de ganho quase nulo raramente são estimáveis, e certificar "ganho desprezível" (IC97,5 < 1e-3) quase nunca ocorre (≤ 10%, exceto 0071 com 45%). Logo H3-D é provavelmente não testável com estes desenhos.
**4b-ii (depois de `predict`, antes de `score`).** O mesmo pipeline roda nos parâmetros previstos de cada dataset estimável (300 réplicas) e fornece os percentis 5 de H1, H2 e H3-D. Commit antes de abrir qualquer escore.

## 4d. Resultado do `predict` e limiares congelados (08/12, commits cbc2eab e seguinte)
`predict` (só treino; reports/atlas/predict/prediction.json, sha256 766ba893…): **7 de 9 grupos estimáveis**. Fora pela porta: gainey (0058; decomposição inadmissível, â = 1) e vanwoerkom (0063; 40% inadmissível no bootstrap); em mostajabi sai só o 0044 (35%). G_pred dos grupos estimáveis: 0,035 (fried) a 0,069 (westhoff), todos ≥ 1e-3.
4b-ii (reports/atlas/oc_4b_ii/, 300 réplicas): fração consistente média 0,97, **p5 = 6/7**; fração relevante média 0,98, **p5 = 6/7**; H3-D testável em 0% das réplicas.
Os limiares 6/7 foram calibrados condicionalmente aos parâmetros estimados só no treino, antes de qualquer escore no teste; não serão recalibrados, nem para a reserva. Alcance confirmatório: transportabilidade quantitativa da previsão entre grupos estimáveis com ganho previsto positivo; a estimabilidade (7/9) é o segundo resultado.
**Regras finais:** H1 suportada se ≥ 6 dos 7 grupos estimáveis forem consistentes. H2 suportada se ≥ 6 dos 7 tiverem classe observada relevante. **H3-D declarada não testável** antes do escore (todas as classes previstas são "relevante").

## 6. Reserva (etapa final, depois de relatar o desenvolvimento)
Mesmas regras e código, congelados por commit antes de abrir a reserva. Critério: H1 e H2 repetidos. Dartmouth (0004 1/dia irregular; 0005 3/semana) é relatado separadamente como **teste de extrapolação temporal**, sem contar como réplica independente.

## 7. Sensibilidade
Grupo Kuppens sem 0032 (coautoria com o grupo do 0024). Remoção de 0011 e 0071 (ordem assumida). Escore discretizado no lugar do gaussiano.

## 8. Desvios e o que não fazer
Depois de `predict`, nada muda na porta, nos limiares, no estimador nem nas regras de grade, mesmo antes do `score`.
Qualquer desvio é registrado com data e motivo. Nenhum dado da reserva é baixado antes do commit da etapa 6. Não reutilizar os resultados para escolher modelos na reserva.

## 9. Limitações conhecidas
Busca de dados restrita ao openESM. Ordem assumida em 0011 e 0071. Itens com redação "desde o último bipe" e "recentemente" misturam estado e recordação. Licenças CC BY-NC/CC BY: uso acadêmico sem redistribuição comercial.

## Histórico
- v3 (08/12): 4b em duas fases (resolve a circularidade "parâmetros previstos" × "4b antes de predict"); porta de aplicabilidade; inadmissível deixa de ser falha; H3-D discriminante condicional; consistência declarada como acerto preditivo, não especificação. GPT (08/12): GO para as duas fases, H3-D com o mesmo limiar nos dois lados e inconclusivos separados, porta com checagem de cobertura e denominador total; manter o estimador do H1 (ML restrito só se a aplicabilidade real for muito baixa). Segunda rodada (GO): mínimo de 3 grupos estimáveis, denominadores total e condicional, congelamento de tudo após `predict`.
- v1 (c82b09f): primeira versão.
- v2: revisão do GPT, filtrada. Aceitas: métrica que aceita G_obs ≤ 0, Spearman passa a descritivo com permutação, H3 vira exploratória, simulação do pipeline para separar erro de estimação de falha da fronteira, regra para parâmetros inadmissíveis. Nenhuma sugestão dele foi rejeitada desta vez.
