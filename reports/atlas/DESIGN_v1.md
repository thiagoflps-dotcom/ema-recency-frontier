# Atlas openESM — desenho congelado v1 (05/12/2026)

Só metadados (catálogo sha256 ac01df51…). Nenhum dado de desfecho baixado.
Código: src/dynpsy/atlas/design.py; registro: reports/atlas/design_v1.json; semente 20261205; fração de reserva 1/3 dos grupos por estrato.

Regra do item primário (fixada antes dos dados): item geral de tristeza/abatimento/depressão perguntado em todo bipe (momentâneo ou desde o último bipe); se ausente, item geral de ansiedade/nervosismo. Excluídos: itens ligados a contexto (após interação/atividade, sobre uma condição), compostos bipolares, janelas de recordação muito maiores que o intervalo, codificação obscura.

Exclusões pela auditoria de codificação (dos 36 do filtro inicial): 0002 (sem timestamp, agenda incerta), 0017 (redação e categorias obscuras), 0025 (sem item-alvo; só "bashful"), 0040 (recordação de 2 semanas em ESM diário), 0049/0050/0051 (bipolares tenso–relaxado), 0054 (sem item de afeto geral), 0056/0057 (só itens após interação/atividade), 0064/0070 (por evento), 0066 (ansiedade sobre condição), 0073 (crença, não afeto).

Estratos: low = até 4 bipes/dia (inclui 1/dia); high = 5 ou mais.
Reserva (intocada até o teste final): dartmouth (0004, 0005), fisher (0037), kullar (0045), stevens (0053), lydonstaley (0055), neubauer (0062).
Desenvolvimento: fried 0001, hawks 0003, westhoff 0008, kuppens 0011/0012/0031/0032, mostajabi 0042/0043/0044, marian 0052, gainey 0058, blanke 0059, vanwoerkom 0063, muenster 0071.
Sensibilidade prevista: kuppens sem 0032 (coautoria com o grupo Hasselhorn do 0024).

Desempate determinístico do item primário: item chamado exatamente "sad" > "down" > "depressed" > os demais. Em 0003, "sadness_extreme" (K6, "tão triste que nada anima") não é tristeza geral, então fica "depressed".

## Parecer do GPT (05/12) — filtrado
- A troca de estratos foi feita só com metadados e não compromete o desenho prospectivo. Reserva = 6/16 grupos (37,5%). Não refazer o sorteio.
- Dartmouth (os únicos ≤1/dia) fica na reserva como **teste explícito de extrapolação temporal**, reportado à parte; 0004 e 0005 não contam como réplicas independentes.
- No pré-registro: separar desempenho interpolativo e extrapolativo; tratar moderadores como contínuos; definir o horizonte (próximo bipe ou tempo de relógio); agregar primeiro por grupo, para Kuppens e Mostajabi não dominarem; com 10 grupos de desenvolvimento, evitar regressão com muitos moderadores.
- Tristeza e ansiedade não são presumidas dinamicamente equivalentes: domínio entra como moderador.
- Filtrado: "desenho maduro para pré-registro" vale para a parte de seleção. As previsões congeladas por dataset ainda exigem estimar parâmetros nas metades de treino do desenvolvimento.
