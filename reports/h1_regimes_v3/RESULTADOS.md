# H1 v3: teste da fronteira analítica (sintético)

- **Código:** commit e6e0f23 (rodada 1) e 9572de8 (rodada 2, idêntica, acrescida do diagnóstico `kf_level`).
- **Arquivos:** a rodada 1 está em `reports/h1_regimes_v3_run1/`. Na rodada 2 os contrastes originais repetem a rodada 1 exatamente.
- **Status:** completed.
- **Previsões:** fixadas antes desta campanha em `reports/h1_regimes_v2/FRONTEIRA_ANALITICA_fable.md`.

**Desenho.**
- Gerador: o da v2, com nível individual, persistência alta e MCAR de 10%.
- Observação: J itens ordinais por domínio, com carga λ e limiares reescalados (mesmos cortes latentes) ou fixos (0,5–3,5).
- Alvo: o item 1 de cada domínio em t+h.
- Comparadores:
  - `kf`: Kalman com os parâmetros verdadeiros, com o nível tratado como estado constante desconhecido. É o limite teórico da recência.
  - `kf_level`: Kalman só de nível (M = 0). Diagnóstico *post hoc*, não pré-registrado, para separar "estimar melhor o nível" de "recência".
  - `cummean`, `inst+cummean` e `ewma0.3`.
- Ganhos em 10⁻³ nats por observação. IC 95% por bootstrap pareado.

## Fatos da simulação: recência líquida (kf − kf_level) × previsão teórica, h = 1

| σ | λ | J | Observado | IC 95% | Teoria |
|---|---|---|---|---|---|
| 0,03 | 4 | 1 | +0,04 | [−0,10; 0,18] | 0,11 |
| 0,03 | 4 | 3 | +0,42 | [0,23; 0,61] | 0,28 |
| 0,03 | 4 | 5 | +0,58 | [0,32; 0,83] | 0,41 |
| 0,03 | 8 | 1 | +1,50 | [1,06; 1,97] | 1,17 |
| 0,03 | 8 | 3 | +3,51 | [2,87; 4,12] | 2,47 |
| 0,03 | 8 | 5 | +4,36 | [3,65; 5,07] | 3,27 |
| 0,06 | 4 | 1 | +1,04 | [0,66; 1,43] | 0,99 |
| 0,06 | 4 | 3 | +2,79 | [2,25; 3,34] | 2,14 |
| 0,06 | 4 | 5 | +3,41 | [2,76; 4,05] | 2,86 |
| 0,06 | 8 | 1 | +9,13 | [7,97; 10,30] | 8,02 |
| 0,06 | 8 | 3 | +16,04 | [14,53; 17,54] | 13,97 |
| 0,06 | 8 | 5 | +19,05 | [17,43; 20,76] | 17,01 |
| 0,06, baixa persist. | 8 | 3 | +3,11 | [2,53; 3,71] | 2,98 |
| 0,03, limiares fixos | 8 | 1 | +0,87 | [0,52; 1,21] | 0,63 |

1. **Em h = 1, a fórmula acerta a magnitude em todas as 14 células.** O observado fica entre 0,9 e 1,4 vez a previsão. A teoria escalar é levemente conservadora, como esperado, porque o filtro real usa o acoplamento entre domínios.
2. **Na bateria registrada (λ = 4, J = 1, σ = 0,03), a recência fica abaixo do limiar de 10⁻³**: +0,04, com IC que inclui zero. Isso confirma o H1 v2.
3. **A fronteira de 10⁻³ é cruzada aumentando a resolução ou o ruído de processo.** Por exemplo: λ = 8 com J = 1, ou λ = 4 com σ = 0,06.
4. **Escalas previstas.**
   - **σ:** em F (λ = 4, J = 1), ir de σ = 0,03 para 0,06 multiplica o ganho por 20. A teoria previa 16, pela lei σ⁴.
   - **Itens:** o ganho cresce com J e satura, como previsto.
   - **Carga:** quando os limiares são reescalados, o ganho cresce com λ.
5. **Ordem entre domínios.** F ≫ os demais, como previsto. A ordem fina V > T ≈ D > A não se confirmou: A e D aparecem iguais ou acima de T e V.
6. **Horizonte de 7 dias.**
   - Na baixa persistência, a recência é ≈ 0 em h = 7 (+0,01 e +0,05), como previsto.
   - Na alta persistência, o observado em h = 7 fica 2 a 3 vezes acima da teoria. Exemplo: λ = 8, J = 5, σ = 0,06 dá +3,73 contra 1,52.
   - O decaimento de F, G(7)/G(1), é 0,26, contra a¹² = 0,14 previsto.
   - Isso é uma discrepância real da aproximação escalar. Hipótese de trabalho: F recebe informação dos outros domínios via acoplamento, o que torna o decaimento mais lento. Não foi testado.
7. **Critério de refutação 4** (h = 7, domínios com a ≤ 0,6, isto é, A, nunca acima de 0,4): violado de forma marginal em duas células (+0,46 e +0,53, sem IC por domínio). Os critérios 1 (lei σ⁴), 3 (T–V abaixo de 1 na bateria registrada) e 5 não foram violados.
8. **Nível.** O `kf_level` supera o `cummean` em +0,07 a +0,24 em quase todas as células. É o ganho de estimar o nível de forma bayesiana, com encolhimento para a média populacional. Isso explicava o "piso" de ~0,2 do contraste kf − cummean da rodada 1.

## Inferência metodológica

- **O valor preditivo da dinâmica intrapessoal é governado sobretudo pelo SNR do canal.** O ganho cresce com o quadrado da informação de Fisher vezes a variância intrapessoa, e a fórmula analítica prevê sua magnitude em h = 1.
- **Com a resolução da bateria registrada, a média pessoal é suficiente.** Com canais 2× mais discriminativos, ou com 3 a 5 itens por domínio, a recência passa a ter valor mensurável.
- Isso fornece um critério *a priori* para decidir quando vale a pena modelar dinâmica: estimar a informação de Fisher dos itens e a variância intrapessoa antes de ajustar modelos.

## Limitações

- Um único gerador sintético.
- O Kalman usa os parâmetros verdadeiros, então mede o limite e não a viabilidade operacional. A estimação desses parâmetros é o problema de identificabilidade do E0.
- O diagnóstico `kf_level` é *post hoc*.
- O bootstrap não inclui a variância de treino.
- Não há IC por domínio nos contrastes de h = 7.
- A previsão escalar ignora o acoplamento entre domínios.
- D05 OPEN.

## Adendo: ablação do acoplamento (*post hoc*, commit c7890f5, `reports/h1_regimes_v3_ablation/`)

Sugerida pelo GPT. Na ablação, a dinâmica fica só com a diagonal do SYN-001 (sem acoplamento entre domínios), com as variâncias marginais estacionárias preservadas. Os valores de variância realizada estão no results.json. Recência líquida, em 10⁻³ nats:

| Célula | h | Sem acoplamento | Com acoplamento | Teoria escalar |
|---|---|---|---|---|
| λ8 J5 σ0,06 | 1 | +17,4 [15,9; 18,9] | +19,1 | 18,3 |
| λ8 J5 σ0,06 | 7 | +2,4 [1,8; 3,0] | +3,7 | 1,7 |
| λ8 J3 σ0,03 | 1 | +2,7 [2,2; 3,2] | +3,5 | 2,6 |
| λ8 J3 σ0,03 | 7 | +0,37 [0,16; 0,59] | +0,83 | 0,29 |
| λ4 J3 σ0,06 | 1 | +2,3 [1,8; 2,8] | +2,8 | 2,4 |
| λ4 J3 σ0,06 | 7 | +0,18 [−0,03; 0,38] | +0,49 | 0,28 |

**Fato da simulação:**
- Sem acoplamento, o observado fica perto da teoria escalar: entre 0,64 e 1,4 vez nos seis contrastes.
- O excesso em h = 7 cai de 2–3× para até 1,4×.
- O domínio A em h = 7 fica entre −0,01 e +0,18, abaixo de 0,4, o que satisfaz o critério 4.
- O decaimento de F, G(7)/G(1), fica em 0,19, contra a¹² = 0,14.

**Inferência (dentro do modelo):** a discrepância em h = 7 vem sobretudo do acoplamento entre domínios, que a teoria escalar ignora.
