# H1, contrafactuais de desenho (Rowland 0006), 2026-11-30

- **Pré-registro:** OSF https://osf.io/g9qdr, registrado em 29/11 às 21:19:17 BRT, com embargo até 29/11/2027. É uma emenda de yn3ve.
- **Previsões:** congeladas no commit 4b8b9f5, a partir dos parâmetros de treino de 1 item a 6/dia (a = 0,709, s_w² = 230, R = 198).

## Fatos empíricos (nats/passo, B − A re-ajustados no próprio desenho)

| Desenho | n | Previsto | Observado [IC95] | obs/prev | Veredito (50%) | Parâmetros re-ajustados |
|---|---|---|---|---|---|---|
| C1: 2 itens (média de depressed+sad), 6/dia | 103 | 0,130 [0,094; 0,172] | **0,159** [0,125; 0,199] | 1,23 | **consistente** (também a 25%) | a 0,764; s_w² 163; R 111 (previsto R = 99) |
| C2: 3/dia | 90 | 0,033 [0,019; 0,052] | **0,058** [0,041; 0,076] | 1,78 | **não consistente** | a 0,646 por passo (previsto a² = 0,503) |
| C3: 2/dia | 87 | 0,016 [0,008; 0,029] | **indeterminado** | — | refit inadmissível | decomposição ARMA(1,1) degenerada (a = 1, R = 0) |

**Critério pré-registrado:** "suportado" exigiria 3 de 3 consistentes. Houve 1 consistente, 1 não consistente e 1 indeterminado, então o resultado é **não suportado**.
- Ordem prevista: C1 > 6/dia (0,092) > C2. Ela se confirmou como ordem, mas a magnitude de C2 errou.
- O caso de refit inadmissível não estava previsto no pré-registro. Reporto-o como desvio: nenhuma correção foi aplicada a C3.

## Leitura
- **Fato:** o contrafactual de **medida** (mais itens, R/2) acertou. O ganho previsto para 2 itens apareceu, ~23% acima.
- **Fato:** o contrafactual de **frequência** falhou de forma informativa. A autocorrelação a 2 passos (0,646) é muito maior que a² (0,503), ou seja, a dependência decai mais devagar que um AR(1) único.
- **Inferência:** a dinâmica tem mais de uma escala de tempo (componente lento ou deriva). Isso é coerente com a hipótese levantada no Kuczynski. Extrapolar de 6/dia para frequências menores com um AR(1) por slot subestima o ganho.
- **Inferência:** a 2/dia (≈ 24 obs de treino por pessoa), a decomposição sinal-ruído deixa de ser identificável pelo estimador de momentos.
- **Consequência para o artigo:** a fronteira serve para planejar a **qualidade da medida** (itens, κ). Para planejar a **frequência**, ela exige modelar mais de uma escala de tempo. Essa limitação vira resultado do artigo e não deve ser escondida.
