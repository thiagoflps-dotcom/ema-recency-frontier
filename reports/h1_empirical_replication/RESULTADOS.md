# H1, replicação pré-registrada: Rowland (0006) e Beck (0060), 2026-11-30

- **Pré-registro:** OSF https://osf.io/yn3ve, registrado em 2026-11-29 às 21:10:51 BRT, com embargo até 2027-11-29. Previsões congeladas no commit da0017d, antes do escore.
- **Escore:** commit deste arquivo. A regra é a mesma do Kuczynski.

## Fatos empíricos (nats/passo; Kalman AR(1)+nível B − nível A; escore gaussiano; bootstrap por pessoa)

| Dataset | n | Previsto | Observado | IC95 obs | obs/prev | Veredito |
|---|---|---|---|---|---|---|
| Rowland, depressed 0–100 | 103 | 0,077 [0,055; 0,106] | **0,092** | [0,071; 0,114] | 1,18 | consistente, relevante |
| Beck, sad 1–5 | 141 | 0,037 [0,022; 0,066] | **0,033** | [0,015; 0,053] | 0,89 | consistente, relevante |

**Critério pré-registrado: a replicação teve sucesso**, porque os dois datasets são consistentes.

Secundárias pré-especificadas:
- Tolerâncias de 25% e 35%: os dois datasets são consistentes nas duas.
- IC conjunto de obs−pred: Rowland +0,014 [−0,014; 0,041]; Beck −0,004 [−0,040; 0,018]. Os dois contêm zero.
- Contraste ordinal: Rowland > Beck, como previsto.
- Escore discretizado: Rowland 0,085 [0,062; 0,109]; Beck 0,029 [0,012; 0,047].
- Nível bayesiano − cummean: aproximadamente 0 nos dois.
- Tercis de a individual (descritivo): o ganho observado cresce de T1 a T3 nos dois datasets. As previsões por tercil continuam instáveis (Rowland T3 prev. 0,20 vs obs. 0,13; T1 prev. 0,005 vs obs. 0,04), como no Kuczynski.

## Leitura
- **Fato:** em 3 datasets independentes (Kuczynski, Rowland e Beck), com escalas 0–10, 0–100 e 1–5 e amostragens diária, 6/dia e irregular, a fórmula estimada só no treino previu o ganho dentro de 0,9 a 1,45 vez o observado.
- **Inferência:** a fronteira funciona como ferramenta *a priori* no agregado. No nível individual (tercis), não funciona.
- **Limitações:**
  - O Beck é irregular; o passo é o levantamento.
  - Missing de 22,6% no teste do Rowland.
  - "Consistente" significa compatível, não equivalente.
  - O registro no OSF ocorreu depois do congelamento no git. O carimbo de tempo externo é o do OSF, e o hash do commit está no registro.
