# Registro de Matrizes Candidatas M/B/E

## Finalidade

Esta pasta existe para documentar, de forma padronizada, futuras **matrizes candidatas** de
`M`, `B` e `E` — instâncias numéricas propostas para uso técnico em transição
(`validated_transition`) ou simulação. Nenhuma matriz candidata real é criada por esta estrutura.

## Referência normativa

O protocolo de matrizes candidatas está definido em `docs/decisions.md`, decisão **D20**. Esta
pasta apenas fornece o local e o formato de registro; ela não define, altera nem reinterpreta
o protocolo. Em caso de qualquer divergência aparente, `docs/decisions.md` prevalece.

**Git continua sendo a fonte de verdade.** Esta pasta documenta candidatas; não substitui
histórico de commits, `docs/decisions.md` ou `docs/handoff.md`.

**Nenhuma matriz registrada aqui deve ser interpretada como clinicamente validada**, mesmo que
futuramente exista uma candidata na classe epistêmica "clinicamente validada" (não permitida no
estágio atual — ver abaixo).

## Classes epistêmicas permitidas (D20)

1. fixture técnica;
2. matriz sintética exploratória;
3. matriz informada por literatura;
4. matriz calibrada/estimada;
5. matriz clinicamente validada.

## Classes permitidas no estágio atual

No estágio atual, **apenas** as seguintes classes podem ter candidatas registradas:

- fixture técnica;
- matriz sintética exploratória.

Matrizes informadas por literatura, calibradas/estimadas ou clinicamente validadas **não podem
ser registradas neste estágio** (D20).

## Validações obrigatórias antes de uso

Toda matriz candidata deve passar, antes de qualquer uso técnico:

1. `validate_m_candidate`;
2. `validate_b_candidate`;
3. `validate_e_candidate`;
4. `validated_transition`, quando aplicável a um passo de transição;
5. a política D19, quando usada em trajetória (detecção explícita de saída de `[0,1]^5`;
   sem clipping/projeção/saturação/correção automática).

## Proibições

- Não afirmar validade clínica de nenhuma matriz candidata registrada aqui.
- Não afirmar causalidade neurobiológica.
- Não afirmar eficácia terapêutica.
- Não usar qualquer matriz candidata como recomendação assistencial.
- Não criar matriz calibrada/estimada sem dados.
- Não criar matriz informada por literatura sem revisão dirigida.
- Não criar matriz clinicamente validada neste estágio.

## Registro de novas candidatas

Toda futura matriz candidata deve ser registrada a partir de `docs/candidate_matrices/TEMPLATE.md`,
preenchendo todos os campos exigidos por D20.
