# Log de Decisões — Modelagem Dinâmica Psiquiátrica

**Formato:** cada entrada segue o template abaixo.
**Regra:** nenhuma decisão pode ser reaberta silenciosamente. Mudanças exigem nova entrada com referência à entrada anterior.

---

## Template

```
### Dxx — <título curto>

| Campo | Valor |
|-------|-------|
| **ID** | Dxx |
| **Pergunta** | ... |
| **Bloqueia** | Mxx |
| **Status** | OPEN / DECIDED / DEFERRED |
| **Decisão** | — |
| **Justificativa** | — |
| **Evidência / Origem** | ... |
| **Data** | AAAA-MM-DD |
| **Responsável** | ... |
```

---

## Decisões

### D01 — Vetor contextual ativo do M2-core

| Campo | Valor |
|-------|-------|
| **ID** | D01 |
| **Pergunta** | Dado que o vetor contextual original de 6 componentes foi recuperado documentalmente (D02), qual é o vetor contextual `c_t` efetivamente ativo (usado em `E`) para o M2-core? |
| **Bloqueia** | M2 |
| **Status** | DECIDED |
| **Decisão** | Para o M2-core, o contexto ativo é reduzido para `c_t^{M2-core} = [S_t, Caff_t, Alc_t]^T`. `PA_obs,t`, `Soc_t` e `R_t` permanecem congelados/documentais para extensões futuras: não são apagados conceitualmente; não entram no `E` ativo do M2-core; equivalentemente, suas colunas em `E` ficam inativas/congeladas no M2-core. Reintrodução futura exige nova decisão científica. `R_t` não é redefinido por plausibilidade: usa-se exclusivamente a definição documental recuperada em D02 — irregularidade de rotina e sono — sem atribuição de escala, unidade ou regra operacional. |
| **Justificativa** | A recuperação documental de D02 confirma a origem e a semântica do vetor de 6 componentes, mas não resolve escala, unidade, intervalo, fonte de dados nem regra de agregação de `PA_obs,t`, `Soc_t` e `R_t`. Restringir o `E` ativo do M2-core aos três componentes com equivalência documental suficiente (`S_t`, `Caff_t`, `Alc_t`) preserva a arquitetura já decidida em D16 (`dim(c_t)=3`, `E∈R^{5×3}`) sob a nomenclatura M2-core, sem inventar valores para os componentes congelados nem tratar detalhes de operacionalização futura como bloqueadores arquiteturais. |
| **Evidência / Origem** | `docs/decisions.md` D02 (2026-07-09), D16 (2026-06-28); `HANDOFF_CLAUDE_CODE_V1.md` §6; materiais herdados dos Chats 03/04 |
| **Data** | 2026-07-09 |
| **Responsável** | Pesquisador (Thiago Lopes) |

Classe epistêmica: proposta operacional (composição do contexto ativo; congelamento documental dos componentes restantes).

---

### D02 — Recuperação documental de `c_t`

| Campo | Valor |
|-------|-------|
| **ID** | D02 |
| **Pergunta** | Qual é o vetor contextual original `c_t` recuperado dos materiais herdados dos Chats 03/04, e qual é sua equivalência documental componente a componente? |
| **Bloqueia** | M2 (extensão futura de `c_t`), M4 |
| **Status** | DECIDED |
| **Decisão** | O vetor contextual original recuperado dos materiais herdados dos Chats 03/04 é `c_t = [S_t, Caff_t, Alc_t, PA_obs,t, Soc_t, R_t]^T`, com equivalência documental: `S_t` = estresse percebido ou daily hassles; `Caff_t` = dose e horário de cafeína; `Alc_t` = álcool, rebote e padrão recente de risco; `PA_obs,t`/`PA^-_t` = baixa atividade física observada ou sedentarismo; `Soc_t`/`Soc^-_t` = solidão, conflito ou baixo suporte social; `R_t`/`R^-_t` = irregularidade de rotina e sono. Registra-se explicitamente que `PA_obs,t ≠ u_PA,t`: atividade física observada é comportamento medido (contexto); atividade física prescrita é intervenção (ver D08-A). D02 é recuperada em nível suficiente para o M2-core; escala, unidade, intervalo, fonte de dados e regra de agregação específica de cada variável permanecem como detalhes de operacionalização futura, não como bloqueadores da arquitetura do M2-core (ver D01). |
| **Justificativa** | A recuperação documental restaura a origem e a semântica pretendida do vetor de 6 componentes citado em `HANDOFF_CLAUDE_CODE_V1.md` §6 e em D16, sem inventar definições novas. Distinguir `PA_obs,t` de `u_PA,t` evita confundir observação de contexto com intervenção prescrita, preservando a proibição registrada em `CLAUDE.md` ("não confundir `PA_obs` com `u_PA`"). Registrar o nível de recuperação como "suficiente para M2-core" evita tratar detalhes de operacionalização pendentes como bloqueadores arquiteturais, consistente com D16. |
| **Evidência / Origem** | Materiais herdados dos Chats 03/04 (recuperação documental); `HANDOFF_CLAUDE_CODE_V1.md` §6; `docs/decisions.md` D16; `CLAUDE.md` (proibições) |
| **Data** | 2026-07-09 |
| **Responsável** | Pesquisador (Thiago Lopes) |

Classe epistêmica: fato documental recuperado (equivalência semântica dos componentes); detalhes de operacionalização (escala, unidade, fonte, agregação) permanecem especulação/pendência futura.

---

### D03 — Arquitetura de observação e observabilidade

| Campo | Valor |
|-------|-------|
| **ID** | D03 |
| **Pergunta** | Qual é a arquitetura do modelo de observação `y_t`? `y_t` é um vetor fixo diário completamente observado, ou uma estrutura multicanal e multirrate? Quais são as classes mínimas de indicadores por estado latente e as restrições de separabilidade e frequência? |
| **Bloqueia** | M2 (nível arquitetural — resolvido), M4 (família distribucional e `phi_k`, ver D04) |
| **Status** | DECIDED |
| **Decisão** | O modelo de observação **não** é um vetor fixo diário completamente observado. Adota-se arquitetura multicanal e multirrate: `𝒴_t = {y_{k,t} : k ∈ 𝒦_t}`, onde `k` indexa o canal observacional e `𝒦_t` é o conjunto de canais observados ou programados para o dia `t`. Cada canal segue `y_{k,t} ~ p_k(y_{k,t} | x_t, c_t; φ_k)` somente quando observado ou programado, sem presumir matriz linear `H`. Observações podem ser diárias, subdiárias, semanais, mensais, assíncronas ou planejadamente esparsas. |
| **Justificativa** | Uma estrutura multicanal/multirrate acomoda a heterogeneidade real de instrumentos clínicos (autorrelato diário, EMA, escalas semanais, medidas funcionais esparsas) sem forçar agregação artificial ou presumir um operador de mensuração linear único, preservando D09 (grade diária de `x_t`) e D17 (baseline Markoviano) como camadas distintas da camada observacional. |
| **Evidência / Origem** | `HANDOFF_CLAUDE_CODE_V1.md` §5.4; `reports/specification_audit.md` B3, L03; `docs/decisions.md` D09 (§Observações multirrate, §Convenção de sono); deliberação em Chat 05B |
| **Data** | 2026-07-09 |
| **Responsável** | Pesquisador (Thiago Lopes) |

Classe epistêmica: proposta operacional (arquitetura observacional e restrições de observabilidade; família distribucional, thresholds e `φ_k` diferidos para D04).

#### Classes mínimas de indicadores

| Estado | Classe conceitual de indicadores |
|--------|-----------------------------------|
| `T_t` | Preocupação, ameaça antecipada, dificuldade de controle, ruminação ansiosa |
| `A_t` | Tensão, inquietação, sintomas autonômicos, hiperalerta, agitação cognitiva/somática |
| `D_t` | Latência, despertares, duração, qualidade subjetiva, regularidade e repercussão diurna do sono |
| `V_t` | Evitação, redução de engajamento, inércia, não realização de atividades planejadas, retraimento comportamental |
| `F_t` | Prejuízo ocupacional, social, doméstico, acadêmico, autocuidado e papéis funcionais |

Estes são domínios observacionais mínimos, não instrumentos finais. A seleção de instrumentos específicos permanece fora do escopo de D03.

#### Separabilidade

D03 exige:

1. Indicadores relativamente seletivos para `T_t` e `A_t`;
2. Indicadores distintos para `V_t` e `F_t`;
3. Indicador temporalmente alinhado para `D_t`;
4. Medida funcional externa, ainda que esparsa, para `F_t`.

Registra-se explicitamente:
- Escore global de ansiedade **não** identifica separadamente `T_t` e `A_t`.
- Passos, produtividade e tempo ativo podem informar `V_t` e `F_t`, mas **não** são medidas puras.
- Um indicador por estado é necessário, mas **não** suficiente, para identificabilidade plena.

#### Sono — preservação da convenção D09

Preserva-se a convenção já registrada em D09: `D_t` é a disrupção da noite que termina na manhã do dia `t`. Registra-se para D03:
- O relato matinal da noite anterior é `y_{D,t}`.
- O sono da noite seguinte pertence a `D_{t+1}`.
- Álcool, cafeína, estresse e intervenções durante o dia `t` podem influenciar `D_{t+1}`.
- Informação da noite seguinte **não** pode ser usada para medir retrospectivamente `D_t`.

#### Frequências — proposta arquitetural

| Estado | Frequência proposta |
|--------|----------------------|
| `T_t` | Observação diária ou EMA agregável/associável ao dia |
| `A_t` | Observação diária ou EMA agregável/associável ao dia |
| `D_t` | Observação diária, preferencialmente matinal |
| `V_t` | Observação diária ou vários dias por semana |
| `F_t` | Observação semanal ou esparsa planejada; diária apenas como indicador leve opcional |

`F_t` evolui diariamente no vetor de estado (D09), mesmo quando `y_{F,t}` é semanal — a frequência de observação não altera a frequência de evolução do estado latente.

#### Ausência planejada e missingness

Distinguem-se quatro situações:

1. Canal não programado naquele dia;
2. Canal programado mas não respondido;
3. Observação inválida;
4. Múltiplas observações subdiárias associadas ao mesmo dia.

Missingness não planejado (situações 2 e 3, mecanismos MAR/MNAR, abandono, dados inválidos) é transferido integralmente para D15. D03 define apenas a arquitetura de canais e sua programação; não resolve o mecanismo de ausência.

#### Dependências — D04

D04 deverá definir: família de distribuição por canal; tipo de variável (ordinal, contínua, binária, contagem); thresholds; parâmetros `φ_k`; cargas/cross-loadings; modelo de mensuração final. D03 não antecipa nenhum desses elementos.

#### Dependências — D15

D15 deverá definir: missingness não planejado; mecanismos MAR/MNAR; abandono; dados inválidos. D03 apenas distingue conceitualmente ausência planejada de missingness não planejado, sem definir o mecanismo.

#### Interpretações proibidas

D03 não autoriza:
- Tratar `y_t` como observação direta de `x_t`.
- Assumir indicadores puros sem erro.
- Inferir mecanismo neurobiológico a partir de escalas, comportamento, HRV, actigrafia ou wearables.
- Confundir funcionamento (`F_t`) com gravidade total de sintomas.
- Usar matriz linear `H` como pressuposto.

---

### D04 — Arquitetura mista de observação e primeiro canal implementável (ordinal cumulativo)

| Campo | Valor |
|-------|-------|
| **ID** | D04 |
| **Pergunta** | Qual família distribucional é adotada para observações ordinais (e.g., logit acumulado proporcional, modelo de resposta gradual, modelo de escala de classificação)? Qual é a estrutura e dimensão de `phi_i`? |
| **Bloqueia** | M4 |
| **Status** | DECIDED |
| **Decisão** | O modelo de observação é misto por canal e preserva a estrutura multicanal/multirrate de D03: `Y_t = {y_{k,t} : k ∈ K_t}`. O primeiro tipo de canal implementável é **ordinal cumulativo**. Para `y_{k,t} ∈ {1,...,J_k}`: `P(y_{k,t} ≤ j | x_t, c_t) = G_k(τ_{k,j} - η_{k,t})`, `j = 1,...,J_k-1`, com `η_{k,t} = a_k^T x_t + b_k^T c_t`, `a_k ∈ R^5`, `b_k ∈ R^3` e `τ_{k,1} < ... < τ_{k,J_k-1}`. `G_k` poderá ser logística (OrderedLogit) ou normal padrão (OrderedProbit); a escolha entre as duas fica diferida para a implementação do primeiro canal. Canais contínuos serão reservados a observações com suporte efetivamente contínuo e justificativa de escala — itens ordinais não devem ser tratados como contínuos por conveniência. Canais binários/evento serão usados para ocorrências discretas observadas em uma janela temporal; canais de contagem somente quando o processo observacional exigir. |
| **Justificativa** | Grande parte dos instrumentos clínicos relevantes (escalas de item único ou sumarizadas em categorias ordenadas) tem suporte ordinal, não contínuo; tratar esses itens como contínuos por conveniência mascararia a estrutura de mensuração real. Fixar o modelo cumulativo com `η_{k,t}` linear em `x_t` e `c_t` mantém a observação consistente com a dinâmica linear já decidida (D17) sem introduzir não linearidade na camada latente. Diferir a escolha `OrderedLogit` vs. `OrderedProbit` evita comprometer `G_k` antes de haver um canal concreto para validar a escolha. Reservar canais contínuos, binários/evento e de contagem para os suportes que efetivamente os justificam preserva a heterogeneidade de instrumentos já prevista pela arquitetura multicanal de D03. |
| **Evidência / Origem** | `HANDOFF_CLAUDE_CODE_V1.md` §5.4; `reports/specification_audit.md` B4, L04, NB5, NB12; `docs/decisions.md` D03; instrução explícita do pesquisador em 2026-07-10 |
| **Data** | 2026-07-10 |
| **Responsável** | Pesquisador (Thiago Lopes) |

#### Escopo desta decisão

Permanecem fora do escopo de D04:

- estimação de parâmetros;
- verossimilhança computacional e inferência;
- ruído de processo;
- implementação de código ou notebook;
- alterações na dinâmica do M2-core.

Classe epistêmica: proposta operacional (arquitetura mista de observação e especificação do primeiro tipo de canal; escolha `G_k` e valores de `a_k`, `b_k`, `τ_{k,j}` diferidos).

---

### D05 — Distribuição e estrutura de `w_{i,t}`

| Campo | Valor |
|-------|-------|
| **ID** | D05 |
| **Pergunta** | Qual é a distribuição do ruído de processo `w_{i,t}`? A covariância `Q_i` é diagonal, bloco-diagonal ou livre? |
| **Bloqueia** | M3 |
| **Status** | OPEN |
| **Decisão** | — |
| **Justificativa** | — |
| **Evidência / Origem** | `HANDOFF_CLAUDE_CODE_V1.md` §5.3; `reports/specification_audit.md` B5, L05 |
| **Data** | — |
| **Responsável** | Pesquisador |

---

### D06 — Parametrização de `{A_i, B_i, E_i}` em termos de `theta_i`

| Campo | Valor |
|-------|-------|
| **ID** | D06 |
| **Pergunta** | Como os parâmetros individuais `theta_i` entram nas matrizes `A_i`, `B_i` e `E_i`? O MVP usa matrizes diretas (sem parametrização por `theta_i`) ou parametrização funcional explícita? |
| **Bloqueia** | M2 |
| **Status** | OPEN |
| **Decisão** | — |
| **Justificativa** | — |
| **Evidência / Origem** | `HANDOFF_CLAUDE_CODE_V1.md` §8; `reports/specification_audit.md` B6, L06 |
| **Data** | — |
| **Responsável** | Pesquisador |

---

### D07 — Domínio de `x_t`

| Campo | Valor |
|-------|-------|
| **ID** | D07 |
| **Pergunta** | O vetor de estado pertence a `R^5` (ilimitado) ou cada componente tem limites explícitos `[x_min, x_max]`? Qual é a política para estados fora do domínio (clipping, rejeição, aviso)? |
| **Bloqueia** | M2 |
| **Status** | DECIDED |
| **Decisão** | Espaço matemático: `x_t ∈ R^5` (a dinâmica linear é definida em todo `R^5`). Região operacional admissível do MVP: `X = [0,1]^5`, com 0 = ausência de comprometimento e 1 = comprometimento máximo de referência por domínio. `x_0 ∈ X` é obrigatório; `x_0 ∉ X` é inválido. Uma trajetória é válida se e somente se `x_t ∈ X` para todo `t`; qualquer `x_t ∉ X` invalida a configuração avaliada. Não há correção automática (sem clipping, saturação, projeção ou não linearidade — D17): saída de `X` é detectada e sinalizada como inválida. `X` é critério de admissibilidade, não fronteira dinâmica. O mapeamento entre `x_t` normalizado e as observações `y_t` fica a cargo do modelo de mensuração (D03), sem presumir operador linear. |
| **Justificativa** | Fornece a M2 critérios objetivos de inicialização e validação sem introduzir não linearidade, preservando o baseline linear/Markoviano de 1ª ordem (D10, D17). Manter `R^5` como espaço e `[0,1]^5` como região admissível separa a definição matemática (que permite detectar instabilidade/parâmetros inválidos) do intervalo clinicamente interpretável. Normalização em `[0,1]` é coerente com a convenção "maior = pior" sem inventar escalas absolutas. |
| **Evidência / Origem** | `HANDOFF_CLAUDE_CODE_V1.md` §5.1, §9; `reports/specification_audit.md` B7, L07; `docs/decisions.md` D12, D17; deliberação em Chat 05B |
| **Data** | 2026-06-30 |
| **Responsável** | Pesquisador (Thiago Lopes) |

Classe epistêmica: proposta operacional.

---

### D08-A — Ontologia das intervenções: composição e dimensão de `u_t`

| Campo | Valor |
|-------|-------|
| **ID** | D08-A |
| **Pergunta** | Quais canais terapêuticos compõem `u_t` no MVP? Qual é `dim(u_t)`? Quais são os significados semânticos de cada canal e as restrições ontológicas associadas? |
| **Bloqueia** | M2 (composição e dimensão de `B`) |
| **Status** | DECIDED |
| **Decisão** | `u_t = [u_Psy^(p), u_Sleep^(s), u_Pharm^(r)]^T`, `dim(u_t) = 3`. Consequentemente `B ∈ R^{5×3}`. A dimensão de `B` não define valores, sinais, zeros estruturais nem efeitos clínicos — esses elementos permanecem pendentes para D13. |
| **Justificativa** | Três canais cobrem os tratamentos de primeira linha para ansiedade persistente com comorbidades de sono: intervenção psicológica estruturada, protocolo não farmacológico de sono e regime farmacológico. A separação em canais distintos preserva a possibilidade de modelar efeitos diferenciais sem assumir identidade entre protocolos. A agregação dentro de cada canal é permitida somente porque os componentes pertencem ao mesmo protocolo fixo; se a composição variar, é necessária nova configuração de protocolo ou nova decisão de separação de canais. |
| **Evidência / Origem** | `HANDOFF_CLAUDE_CODE_V1.md` §7; `reports/specification_audit.md` B8, L08, NB1; instrução explícita do pesquisador em 2026-06-28 |
| **Data** | 2026-06-28 |
| **Responsável** | Pesquisador (Thiago Lopes) |

#### Semântica geral de `u_t`

- `u_t` representa **exposição terapêutica efetivamente recebida**.
- `u_t` **não** representa eficácia, resposta clínica nem mecanismo terapêutico.
- Os superíndices `(p)`, `(s)` e `(r)` são metadados da configuração experimental.
- Os protocolos ou regimes permanecem **fixos dentro de cada experimento**.
- Protocolos ou regimes diferentes exigem **configurações experimentais distintas**.

#### Canal psicológico — `u_Psy^(p)`

`u_Psy^(p)` é a exposição efetivamente recebida a um **protocolo psicológico estruturado, fixo e previamente especificado**.

Restrições registradas:
- A agregação de componentes é permitida apenas porque eles pertencem ao mesmo protocolo fixo.
- Não se afirma que CBT, exposição, relaxamento aplicado, psicoeducação ou ativação comportamental possuem dinâmica ou efeitos idênticos.
- Caso a composição varie, será necessária nova configuração de protocolo ou nova decisão para separar canais.
- CBT-I **não** pertence a este canal.

#### Canal de sono — `u_Sleep^(s)`

`u_Sleep^(s)` é a exposição efetivamente recebida a um **protocolo não farmacológico estruturado de sono, fixo e previamente especificado**.

Restrições registradas:
- Sua presença não significa indicação para todas as trajetórias.
- Não implica independência causal de `D_t`.
- Farmacoterapia para sono **não** pertence a esse canal.
- Higiene do sono isolada **não** constitui o protocolo de referência do MVP.
- Causas médicas primárias do sono permanecem fora do recorte ou como critérios de exclusão/restrição.

#### Canal farmacológico — `u_Pharm^(r)`

`u_Pharm^(r)` é a exposição efetivamente recebida a um **regime farmacológico fixo e explicitamente identificado**.

Restrições registradas:
- `(r)` não significa "medicação em geral".
- Moléculas ou classes diferentes **não** são intercambiáveis dentro de um único regime.
- Início, titulação, manutenção, ajuste e retirada **não** devem ser tratados silenciosamente como intensidades equivalentes.
- Nenhuma molécula ou dose universal está definida.
- Benzodiazepínicos, hipnóticos, antipsicóticos adjuvantes e outros regimes permanecem fora do núcleo inicial, salvo nova decisão.
- Efeitos adversos, ativação ou insônia inicial, retirada, interações e contraindicações devem ser descritos como **possibilidades dependentes do regime**, não como efeitos obrigatórios.

#### Prescrição, entrega e exposição

Registro conceitual:

- `a_t` = ação prescrita ou oferecida
- `h_t` = proporção entregue ou recebida
- `u_t = h_t ⊙ a_t`

Para o baseline determinístico, registra-se a hipótese `h_t = 1` (vetor de uns). Sob essa hipótese, `u_t` e `a_t` coincidem numericamente, mas **mantêm significados conceituais distintos**. `u_t` continua significando exposição recebida.

#### Elementos fora do vetor direto

| Elemento | Posição no MVP |
|----------|---------------|
| Atividade física prescrita | Extensão futura; não canal obrigatório do MVP |
| Exposição e relaxamento aplicado | Componentes possíveis do protocolo psicológico; não canais próprios |
| Manejo de álcool e cafeína | Fora de `u_t` no MVP — ver nota abaixo |
| Suporte e coordenação de cuidado | Modificadores futuros de entrega ou contexto |
| Preferência, carga terapêutica, efeitos adversos, contraindicações, escalonamento | Restrições ou custos futuros; não componentes atuais de `u_t` |

**Nota sobre álcool e cafeína:** a exclusão não decorre de "dupla contagem". O baseline não possui dinâmica explícita para `c_t`. Portanto, intervenções sobre álcool e cafeína serão representadas no MVP por trajetórias ou cenários exógenos diferentes de `Alc_t` e `Caff_t`. Uma futura intervenção modificadora de contexto exigirá equação própria para a evolução de `c_t` ou mapeamento explícito entre intervenção e contexto.

#### Aditividade de `Bu_t`

`Bu_t` é aditivo por construção do baseline linear. Isso **não** constitui evidência de sinergia, antagonismo, superioridade de combinação nem independência causal entre tratamentos.

#### Escopo de D13

D13 receberá somente: convenção de sinais de `B`, zeros estruturais, restrições direcionais e hipóteses sobre quais canais podem afetar quais estados. D13 **não** receberá: função de custo, preferência, contraindicações, carga terapêutica, efeitos adversos nem escalonamento de cuidado.

---

### D08-B — Domínio, unidade e representação diária das intervenções

| Campo | Valor |
|-------|-------|
| **ID** | D08-B |
| **Pergunta** | Qual é o domínio de cada `u_{j,t}`? Qual é o significado operacional de 0, 1 e valores intermediários? Como dose, frequência, sessões, fidelidade e adesão são representados dentro do índice diário? |
| **Bloqueia** | M2 |
| **Status** | DECIDED |
| **Decisão** | `u_{j,t} ∈ [0,1]`. Cada componente é um índice diário normalizado, específico do protocolo ou regime, de exposição terapêutica efetivamente recebida. Formalmente: `u_{j,t} = g_j(z_{j,t}; η_j)`, onde `z_{j,t}` contém medidas observáveis da exposição recebida, `η_j` contém metadados e regras fixas, e `g_j` é uma função determinística, reproduzível, monotônica, limitada a `[0,1]` e fixa dentro do experimento. |
| **Justificativa** | A normalização em `[0,1]` permite representar intensidade relativa de exposição sem escala absoluta, mantendo comparabilidade intracanal ao longo do tempo. A função `g_j` é canal-específica porque diferentes modalidades (sessão, dose, prática) têm estruturas de mensuração heterogêneas. A representação formal `u_{j,t} = g_j(z_{j,t}; η_j)` torna explícito que a codificação numérica depende de decisões de protocolo, não apenas de observação clínica. |
| **Evidência / Origem** | `HANDOFF_CLAUDE_CODE_V1.md` §7; `reports/specification_audit.md` B8, L08, NB1; D08-A (2026-06-28); D09 (2026-06-28); deliberação em Chat 05B |
| **Data** | 2026-06-28 |
| **Responsável** | Pesquisador (Thiago Lopes) |

#### Semântica dos valores

| Valor | Significado |
|-------|------------|
| `u_{j,t} = 0` | Nenhuma exposição daquele canal foi recebida durante o dia `t` |
| `u_{j,t} = 1` | Exposição diária de referência integral definida pelo protocolo ou regime `(p)`, `(s)` ou `(r)` |
| `u_{j,t} ∈ (0,1)` | Fração da exposição de referência segundo `g_j` |

Registra-se explicitamente que:
- `1` não significa tratamento máximo, eficácia máxima, dose máxima nem resposta completa.
- Valores iguais entre canais distintos não possuem equivalência terapêutica.
- Comparações quantitativas entre canais são válidas apenas quando as normalizações forem explicitamente consideradas ou as codificações forem comparáveis por desenho.

#### Canal psicológico — `u_Psy^(p)`

- Representa exposição a um protocolo psicológico fixo.
- Pode agregar sessão e prática somente se `(p)` definir componentes, pesos e regra de agregação.
- Não permite inferência sobre a eficácia isolada de cada componente.
- Exige nova configuração de protocolo ou nova decisão se os componentes precisarem ser separados.

#### Canal de sono — `u_Sleep^(s)`

- Representa exposição a protocolo não farmacológico de sono.
- Pode agregar sessão e prática somente segundo regra fixa de `(s)`.
- Não representa qualidade do sono, melhora do sono nem resultado clínico.
- É conceitualmente distinto de `D_t` (estado de disrupção do sono).

#### Canal farmacológico — `u_Pharm^(r)`

- Representa exposição diária recebida a regime farmacológico fixo.
- Exige identificação de molécula, formulação, via, programação e fase do regime.
- Não representa concentração plasmática, ocupação receptorial, farmacodinâmica, eficácia nem resposta clínica.
- Não codifica silenciosamente início, titulação, manutenção e retirada como níveis intercambiáveis de um mesmo regime.

#### Agregação diária

Não há função universal de agregação. Cada protocolo ou regime deve fornecer sua própria `g_j`. A função pode utilizar soma, média, máximo ou ponderação somente quando pré-especificado em `η_j` e clinicamente coerente com o protocolo.

Não se devem misturar silenciosamente: dose; frequência; sessões; módulos; fidelidade; adesão; eficácia.

#### Metadados mínimos exigidos por protocolo ou regime

Cada `(p)`, `(s)` ou `(r)` deve especificar:

1. Identificador e versão do protocolo ou regime
2. Descrição clínica
3. Componentes incluídos e excluídos
4. Programação de referência
5. Variáveis `z_{j,t}` e como são coletadas
6. Função `g_j` completa
7. Parâmetros `η_j`
8. Definições operacionais de 0 e 1
9. Regra para valores intermediários
10. Regra de agregação diária
11. Fase terapêutica (e.g., início, manutenção)
12. Hipóteses e limitações conhecidas

#### Hipótese de entrega — preservação de D08-A

Preserva-se a decomposição `u_t = h_t ⊙ a_t`. No baseline determinístico, `h_t = 1` (vetor de uns), representando entrega e adesão perfeitas. Essa hipótese impede conclusões sobre adesão, abandono, fidelidade, aceitabilidade e efetividade naturalística. `h_t` não é adicionado ao vetor de estados.

#### Relação com B

- `B_{·j}` depende da normalização `g_j`: mudar `g_j` altera o significado interpretativo da coluna de `B`.
- Magnitudes de colunas de `B` não são diretamente comparáveis entre canais sem considerar as normalizações.
- A codificação deve permanecer fixa em experimentos comparáveis para que os parâmetros de `B` sejam interpretáveis consistentemente.
- A linearidade entre exposição codificada e transição de estados é hipótese do baseline linear; não constitui afirmação sobre a relação dose–resposta real.
- Sinais, zeros estruturais e restrições direcionais de `B` continuam pendentes para D13.
- Valores numéricos de `B` não são definidos aqui.

#### Temporalidade não representada no baseline

Os seguintes elementos **não são representados** na equação baseline com `Δt = 1 dia`:

- Sequência intradiária de exposição
- Latência explícita entre exposição e efeito
- Farmacocinética e farmacodinâmica
- Acúmulo independente dos estados clínicos
- Tolerância
- Síndrome de retirada
- Distinção entre efeitos agudos e tardios
- Memória terapêutica não resumida em `x_t`

Preserva-se a distinção: persistência mediada pelos estados clínicos pode ocorrer no baseline via `x_{t+2} = M x_{t+1} + ...`; dependência histórica terapêutica adicional exigiria nova formulação.

---

### D09 — Escala temporal do baseline: `Δt = 1 dia`

| Campo | Valor |
|-------|-------|
| **ID** | D09 |
| **Pergunta** | Qual é a unidade do índice temporal `t`? Se diferentes canais de observação têm frequências distintas, como isso é formalizado? |
| **Bloqueia** | M2, M3 |
| **Status** | DECIDED |
| **Decisão** | `Δt = 1 dia`. Todos os cinco estados `x_t = [T_t, A_t, D_t, V_t, F_t]^T` evoluem na mesma grade diária. O índice `t` representa um dia clínico. Esta é uma proposta operacional do MVP, não uma constante clínica universal nem a única escala temporal cientificamente válida. |
| **Justificativa** | Passo horário não é universalmente inválido, mas foi rejeitado para o MVP porque exigiria representação intradiária mais complexa, produziria mudanças pequenas por transição para vários estados e poderia reduzir a relação sinal–ruído. Passo semanal não é universalmente inválido, mas foi rejeitado porque agregaria excessivamente flutuações relevantes de sono, ameaça, arousal e evitação. O passo diário é a escala natural de observações clínicas recorrentes como avaliações matinais de sono, autorrelatos de sintomas e registros de uso de substâncias. |
| **Evidência / Origem** | `HANDOFF_CLAUDE_CODE_V1.md` §5.2, §10; `reports/specification_audit.md` B9, L09, L17; deliberação em Chat 05B |
| **Data** | 2026-06-28 |
| **Responsável** | Pesquisador (Thiago Lopes) |

#### Grade temporal única

Todos os cinco estados evoluem na mesma grade diária. Não há grades separadas dentro da equação baseline:

```
x_{t+1} = M x_t + B u_t + E c_t + w_t
```

A notação `M` designa a matriz de transição de estados. `A_t` é reservado para o estado de arousal. O índice `t` representa um dia clínico.

Observação semanal ou mensal de um estado não altera sua frequência de evolução na equação de transição.

#### Convenção temporal

| Quantidade | Significado |
|-----------|-------------|
| `x_t` | Estado latente associado ao dia clínico `t` |
| `u_t` | Exposição terapêutica agregada durante o dia `t` |
| `c_t` | Contexto agregado durante o dia `t` |
| `x_{t+1}` | Estado latente associado ao dia clínico seguinte |
| `y_t` | Observações atribuídas ao dia `t`, conforme regras de timestamp, alinhamento e mensuração a serem definidas em D03 |

O baseline representa efeitos de um dia para o dia seguinte e não resolve dinâmica intradiária.

#### Convenção de sono — `D_t`

`D_t` é a disrupção do sono da **noite que termina na manhã do dia `t`**.

Registra-se que:
- A avaliação matinal dessa noite é atribuída a `y_{D,t}`.
- O sono da noite seguinte pertence a `D_{t+1}`.
- Contextos e intervenções durante o dia `t` podem contribuir para `D_{t+1}`.
- Informação da noite seguinte não pode ser usada retrospectivamente para estimar `x_t`.

Não há modelo circadiano ou intradiário no baseline.

#### Estado funcional — `F_t`

`F_t` evolui na mesma grade diária. A hipótese de que `F_t` apresenta dinâmica mais lenta permanece aberta para D12; não se registra nenhum valor ou desigualdade numérica para o elemento diagonal de `M` correspondente a `F_t`.

A trajetória de `F_t` pode depender da quinta linha de `M`, de `B`, de `E` e do ruído de processo. A lentidão de `F_t` não se reduz ao elemento diagonal de `M`.

#### Observações multirrate

A grade diária é compatível com:
- observações diárias;
- múltiplas observações subdiárias;
- observações semanais;
- escalas mensais;
- observações assíncronas;
- ausência planejada de mensuração em determinados dias.

D09 não determina que toda EMA subdiária deva ser agregada. Transfere-se para D03 a decisão entre: (1) agregar observações subdiárias ao nível diário; ou (2) associar múltiplas observações ao mesmo estado diário por meio de modelo de mensuração explícito. D03 também deverá definir regras de timestamp, associação entre observação e estado, frequências de observação, observações planejadamente esparsas, missingness não planejado e modelo de mensuração. Não se presume matriz linear `H`.

Distingue-se **ausência planejada de mensuração** de **missingness não planejado**.

#### Intervenções — relação com D08-B

D09 define apenas a unidade temporal diária em que `u_t` será resumido. Isso permite assumir agregação diária de `u_t`, mas não encerra D08-B.

Permanecem em D08-B: semântica de 0 e 1; valores intermediários; protocolo psicológico `(p)`; protocolo de sono `(s)`; regime farmacológico `(r)`; latência; persistência; retirada; fidelidade; adesão não perfeita.

Não se afirma que D09 já distingue operacionalmente sessão, prática e ausência de intervenção.

O baseline pode representar persistência mediada pelos estados clínicos mesmo quando uma intervenção deixa de ser aplicada:

```
x_{t+2} = M x_{t+1} + ...
```

Memória terapêutica adicional não resumida em `x_t`, atrasos regime-específicos ou efeitos diretamente dependentes do histórico permanecem fora do baseline e exigiriam nova formulação.

#### Contextos — relação com D01/D02

Os componentes contextuais `c_t = [S_t, Caff_t, Alc_t]^T` são resumidos em intervalos diários. A representação operacional de cada componente (soma, média, máximo, ocorrência, dose total ou escore subjetivo) não está definida e permanece aberta. A composição completa de `c_t` depende de D01 e D02.

#### Identificabilidade e amostragem

Suficiência amostral e identificabilidade temporal deverão ser avaliadas por simulação, recuperação de parâmetros, restrições estruturais e desenho observacional específico. Não se registram números universais de dias, semanas, transições, observações ou participantes.

#### H1 — horizonte de previsão

`K` passos = `K` dias. Valores de `K`, duração da janela e horizonte de previsão não estão definidos.

#### Dependências

| Decisão | Status após D09 |
|---------|----------------|
| D08-B | Permanece OPEN — D09 é condição necessária, não suficiente |
| D03 | Permanece OPEN — modelo de mensuração, alinhamento, frequências, subdiurno, esparsidade, missingness |
| D12 | Permanece OPEN — estrutura fast/slow e restrições sobre dinâmica de `F_t` |

---

### D10 — Simplificação intencional em M2: modelo sem índice individual

| Campo | Valor |
|-------|-------|
| **ID** | D10 |
| **Pergunta** | M2 deve implementar a versão determinística sem índice `i` (`x_{t+1} = A x_t + B u_t + E c_t`) como baseline verificável, deixando heterogeneidade individual para marco posterior? |
| **Bloqueia** | M2 |
| **Status** | DECIDED |
| **Decisão** | M2 implementa a versão determinística sem índice individual `i`: `x_{t+1} = A x_t + B u_t + E c_t`, com `A ∈ R^{5×5}`, `B ∈ R^{5×3}`, `E ∈ R^{5×3}`, todas fixas e compartilhadas. Nenhum `θ_i` nem matriz indexada por indivíduo entra em M2. Heterogeneidade individual fica diferida para marco posterior, quando D06 e D11 deverão ser resolvidas. |
| **Justificativa** | Baseline linear, Markoviano e de primeira ordem mínimo, priorizando interpretabilidade e identificabilidade. Matrizes livres com heterogeneidade individual seriam não identificáveis (audit RC1). Consistente com o entregável de M2 do HANDOFF §5.3/§M2 e com a formulação `M` sem índice já usada em D09. |
| **Evidência / Origem** | `HANDOFF_CLAUDE_CODE_V1.md` §5.3, §M2; `reports/specification_audit.md` NB4, L13, RC1; `docs/decisions.md` D09; deliberação em Chat 05B |
| **Data** | 2026-06-30 |
| **Responsável** | Pesquisador (Thiago Lopes) |

---

### D11 — Classificação de `theta_i` como fixo / estimável / semente para MVP

| Campo | Valor |
|-------|-------|
| **ID** | D11 |
| **Pergunta** | Quais dos 11 parâmetros de `theta_i` são fixos, estimáveis ou parâmetros-semente para o MVP? `Meta_i` tem definição operacional? |
| **Bloqueia** | M2 (com heterogeneidade individual) |
| **Status** | OPEN |
| **Decisão** | — |
| **Justificativa** | — |
| **Evidência / Origem** | `HANDOFF_CLAUDE_CODE_V1.md` §8; `reports/specification_audit.md` NB2, NB10, L11, L23 |
| **Data** | — |
| **Responsável** | Pesquisador |

---

### D12 — Estrutura de bloco de `A_i` para separação fast/slow

| Campo | Valor |
|-------|-------|
| **ID** | D12 |
| **Pergunta** | Como a separação fast/slow é formalizada em `A`? O coeficiente `A_55` deve refletir alta persistência de `F_t`? Há acoplamento entre os estados rápidos `[T,A,D,V]` e `F_t`? Qual é a condição de estabilidade? |
| **Bloqueia** | M2 |
| **Status** | DECIDED |
| **Decisão** | Convenção: na equação `x_{t+1} = A x_t + ...` (HANDOFF §5.3), `A_ij` é o efeito do estado `j` em `t` sobre o estado `i` em `t+1`. Na ordenação `[T, A, D, V, F]` (índices 1..5), `A ∈ R^{5×5}` é esparsa e triangular inferior. Livres na diagonal: `A_11, A_22, A_33, A_44, A_55` (autopersistência); `A_55` representa alta persistência de `F`, com valor numérico diferido. Acoplamentos livres: `A_21` (T→A), `A_32` (A→D), `A_41` (T→V), `A_51, A_52, A_53, A_54` (T,A,D,V→F). Todos os demais elementos fora da diagonal são fixados em zero. Total: 12 parâmetros não nulos de 25. Como `A` é triangular, seus autovalores são as entradas diagonais; a estabilidade assintótica do baseline exige `|A_ii| < 1` para `i = 1,…,5`. Não se usa "dominância diagonal" nem `ρ(A) ≤ 1` como critério suficiente. Valores numéricos permanecem diferidos. |
| **Justificativa** | Preserva a separação fast/slow (`F` lento e integrador do prejuízo dos estados rápidos) com interpretabilidade, baixo número de parâmetros e critério de estabilidade exato via triangularidade. `A` livre seria não identificável (audit RC1); `A` puramente diagonal não representaria o acúmulo de `F_t`. Consistente com HANDOFF §5.2 e D17 (linear, Markoviano, 1ª ordem; sem switching, múltiplos atratores ou não linearidades). |
| **Evidência / Origem** | `HANDOFF_CLAUDE_CODE_V1.md` §5.2, §5.3; `reports/specification_audit.md` NB3, NB8, L12, L21, RC1, RC2; `docs/decisions.md` D10, D17; deliberação em Chat 05B |
| **Data** | 2026-06-30 |
| **Responsável** | Pesquisador (Thiago Lopes) |

Classe epistêmica: proposta operacional (padrão de esparsidade e condição de estabilidade; valores numéricos diferidos).

---

### D13 — Convenção de sinal das intervenções

| Campo | Valor |
|-------|-------|
| **ID** | D13 |
| **Pergunta** | Dado que valores maiores em `x_t` indicam piora, mais intervenção (`u_j,t` maior) implica entradas negativas em `B_i`? Ou a matriz `B_i` absorve a direção e todas as entradas de `u_t` são não-negativas? |
| **Bloqueia** | M2 |
| **Status** | DECIDED |
| **Decisão** | Convenção: `B_ij` é o efeito direto do canal `j` (colunas `[u_Psy, u_Sleep, u_Pharm]`) sobre o estado `i` (linhas `[T,A,D,V,F]`) em `x_{t+1}`. Como maior estado = piora, elementos livres têm sinal restrito **negativo**. Elementos livres (todos `< 0`): `B_11` (Psy→T), `B_41` (Psy→V), `B_32` (Sleep→D), `B_13` (Pharm→T), `B_23` (Pharm→A). Todos os demais elementos de `B` são fixos em zero, incluindo toda a linha de `F` (`B_51=B_52=B_53=0`): `F_t` só melhora indiretamente via acúmulo reduzido em `A` (`A_51,A_52,A_53,A_54`, D12). Total: 5 parâmetros não nulos de 15. Magnitudes numéricas permanecem diferidas. |
| **Justificativa** | Estrutura mínima, interpretável e clinicamente defensável: cada canal atinge seus alvos proximais (cognitivo/comportamental para Psy; sono para Sleep; ameaça/arousal para Pharm), enquanto efeitos distais fluem pela dinâmica já fixada em `A`, evitando parâmetros redundantes. `B` livre seria não identificável (audit RC1). `F` sem efeito direto preserva seu papel de integrador lento (D12). Sinais restritos codificam a direção terapêutica sob a convenção "maior = pior" sem fixar magnitudes. |
| **Evidência / Origem** | `HANDOFF_CLAUDE_CODE_V1.md` §5.3, §7; `reports/specification_audit.md` NB1, L10, RC1; `docs/decisions.md` D08-A, D08-B, D10, D12, D17; deliberação em Chat 05B |
| **Data** | 2026-06-30 |
| **Responsável** | Pesquisador (Thiago Lopes) |

Classe epistêmica: proposta operacional (padrão de esparsidade e sinais; magnitudes diferidas).

---

### D14 — Versão de Python e dependências para M1

| Campo | Valor |
|-------|-------|
| **ID** | D14 |
| **Pergunta** | Qual é a versão mínima de Python? Quais são as dependências de produção e de desenvolvimento para M1? |
| **Bloqueia** | M1 |
| **Status** | DECIDED |
| **Decisão** | Runtime de referência: Python 3.12.x. Compatibilidade declarada em `pyproject.toml`: `>=3.12,<3.14`. Ambiente de referência para validação inicial: Python 3.12. Gerenciamento inicial: ambiente virtual Python padrão (`venv`). Dependências mínimas de produção para M1: `pydantic`, `PyYAML`. Dependências de desenvolvimento para M1: `pytest`, `pytest-cov`, `ruff`, `mypy`. Dependências científicas (`numpy`, `scipy`, `pandas`, `scikit-learn`) somente serão introduzidas no marco em que forem efetivamente necessárias. Versões exatas deverão ser registradas em arquivo de lock ou equivalente reproduzível durante M1. |
| **Justificativa** | Python 3.12 oferece suporte nativo a `tomllib`, melhorias de tipagem e desempenho, e tem suporte ativo até outubro de 2028. O intervalo `>=3.12,<3.14` evita dependência implícita de versões ainda não lançadas. Separar dependências científicas preserva a clareza sobre o que cada marco introduz. |
| **Evidência / Origem** | `HANDOFF_CLAUDE_CODE_V1.md` §11 (M1); `reports/specification_audit.md` RE3, RE4, D14; instrução explícita do pesquisador em 2026-06-28 |
| **Data** | 2026-06-28 |
| **Responsável** | Pesquisador (Thiago Lopes) |

---

### D15 — Mecanismo de missingness assumido

| Campo | Valor |
|-------|-------|
| **ID** | D15 |
| **Pergunta** | Qual mecanismo de ausência de dados é assumido: MCAR (ausência completamente aleatória), MAR (ausência dependente de observáveis) ou MNAR (ausência dependente de não observáveis)? |
| **Bloqueia** | M5 (permanece bloqueado — ver escopo abaixo) |
| **Status** | DECIDED **apenas para simulação sintética**; OPEN para dados reais |
| **Decisão** | Em experimentos de **simulação sintética**, a ausência de observações é gerada como **MCAR planejada**: cada par canal-tempo é retido de forma independente, com probabilidade fixa e explícita, independente do estado latente, do contexto e do próprio valor observado. MAR e MNAR **não** são implementados. Esta decisão vale exclusivamente como mecanismo gerador em simulação e **não** determina qual mecanismo será assumido para dados empíricos: para dados reais, D15 permanece OPEN e continua bloqueando M5. |
| **Justificativa** | O experimento de ganho incremental do Gate 3 precisa de um mecanismo de ausência explícito para comparar arms sob o mesmo padrão de missingness. MCAR é o mecanismo mais fraco e mais transparente disponível, não exige modelar dependência de observáveis nem de não observáveis, e mantém a comparação entre estimador dinâmico e comparador ROM pareada por construção. Restringir a decisão à simulação evita resolver implicitamente a questão empírica, que depende de dados de coleta ainda inexistentes. |
| **Evidência / Origem** | `HANDOFF_CLAUDE_CODE_V1.md` §5.4; `reports/specification_audit.md` NB11, L18; escopo de simulação fixado na tarefa de realinhamento do Gate 3 (2026-07-26) |
| **Data** | 2026-07-26 |
| **Responsável** | Pesquisador (Thiago Lopes) |

**Nota de escopo (2026-07-26).** A implementação correspondente está em
`dynpsy.experiments.g3_gain_simulation.MissingnessSpec`, cuja taxa é obrigatória
e explícita (sem valor padrão). Nenhum mecanismo MAR ou MNAR foi implementado, e
nenhuma conclusão sobre robustez a MAR/MNAR pode ser derivada deste experimento.

---

### D16 — Dimensão de `c_t` no MVP

| Campo | Valor |
|-------|-------|
| **ID** | D16 |
| **Pergunta** | Qual é `dim(c_t)` no baseline do MVP, dado que D08-A e D09 já pressupõem `c_t = [S_t, Caff_t, Alc_t]^T` em prosa, enquanto `HANDOFF_CLAUDE_CODE_V1.md` §6 e `reports/specification_audit.md` §2.4 descrevem `c_t` de 6 componentes `[S_t, Caff_t, Alc_t, PA_obs,t, Soc_t, R_t]^T`? |
| **Bloqueia** | M2 |
| **Status** | DECIDED |
| **Decisão** | No MVP, `c_t = [S_t, Caff_t, Alc_t]^T`, `dim(c_t) = 3`, `E ∈ R^{5×3}`. `PA_obs,t`, `Soc_t` e `R_t` ficam fora do vetor contextual do MVP e são diferidos para extensão futura. Esta decisão não invalida a formulação ampliada de 6 componentes registrada em `HANDOFF_CLAUDE_CODE_V1.md` §6 — essa formulação permanece válida como especificação histórica e candidata a extensão posterior, mas não é implementada no MVP. |
| **Justificativa** | `PA_obs,t` e `Soc_t` carecem de definição operacional própria e `R_t` é integralmente indefinido (D01 OPEN); nenhum dos três possui fonte primária disponível (D02 OPEN — documento do Chat 04 ausente). Restringir `c_t` aos três componentes com definição menos dependente de fonte ausente permite avançar o MVP sem inventar semântica científica para os componentes indefinidos. |
| **Evidência / Origem** | `docs/decisions.md` D08-A (§Elementos fora do vetor direto, nota sobre álcool/cafeína), D09 (§Contextos); `HANDOFF_CLAUDE_CODE_V1.md` §6; `reports/specification_audit.md` §2.4, B1, B2; deliberação em Chat 05B |
| **Data** | 2026-06-28 |
| **Responsável** | Pesquisador (Thiago Lopes) |

#### Relação com D01 e D02

Na origem desta decisão (2026-06-28), D01 (definição de `R_t`) e D02 (documento canônico do Chat 04) permaneciam OPEN, mas **não bloqueavam mais o MVP** — bloqueavam exclusivamente a extensão futura de `c_t` para 6 componentes. Nenhuma resolução implícita de D01 ou D02 foi feita por esta decisão.

**Atualização (2026-07-09):** D02 e D01 foram posteriormente canonicalizados como DECIDED. D02 recupera documentalmente o vetor original de 6 componentes; D01 define `c_t^{M2-core} = [S_t, Caff_t, Alc_t]^T` como o contexto ativo, mantendo `PA_obs,t`, `Soc_t` e `R_t` congelados/documentais. Essa canonicalização não altera `dim(c_t) = 3` nem `E ∈ R^{5×3}` decididos aqui; apenas formaliza, sob a nomenclatura M2-core, a mesma restrição já registrada nesta decisão.

#### Relação com E

`E ∈ R^{5×3}` no MVP. Se `c_t` for futuramente ampliado para 6 componentes, `E` deverá ser reespecificado; nenhum valor de `E` é definido aqui.

---

### D17 — Fronteiras do baseline: ordem Markoviana e variáveis excluídas do vetor de estado

| Campo | Valor |
|-------|-------|
| **ID** | D17 |
| **Pergunta** | O baseline é Markoviano de primeira ordem? O que conta como histerese genuína versus persistência de estado? Quais construtos permanecem fora do vetor de estado `x_t`? |
| **Bloqueia** | M2 |
| **Status** | DECIDED |
| **Decisão** | O baseline é linear, Markoviano e de primeira ordem: `x_{t+1} = M x_t + B u_t + E c_t + w_t` depende apenas de `x_t`, `u_t`, `c_t` e `w_t` no instante `t`, sem termos de ordem superior nem dependência explícita de `x_{t-1}, x_{t-2}, ...`. Persistência de estado, autorregressão elevada, recuperação lenta e loops de acoplamento entre componentes de `x_t` **não constituem histerese genuína** — são propriedades possíveis de um sistema linear de primeira ordem e não implicam dependência de trajetória, múltiplos atratores nem descontinuidade. Não devem ser adicionados ao vetor de estado: entropia, surpresa, erro de predição, energia livre variacional, custo metabólico, memória genérica, exposição acumulada, ou qualquer "estado de histerese". Qualquer mecanismo cuja transição dependa de memória além de `x_t` exige ampliação formal do vetor de estado (nova variável latente explicitamente adicionada e justificada) ou declaração explícita de um modelo com memória ou não Markoviano — nunca introdução implícita via reinterpretação da dinâmica existente. Histerese, switching, múltiplos atratores, bifurcações e extensões não lineares permanecem fora do baseline. |
| **Justificativa** | Preserva a regra de engenharia de não introduzir black box ou complexidade não justificada (`CLAUDE.md`) e a condição de `HANDOFF_CLAUDE_CODE_V1.md` §5.3 de que extensões não lineares só podem ser propostas após validação do baseline linear, pergunta científica clara, critério de comparação e registro em `docs/decisions.md`. Nomear explicitamente os construtos proibidos evita reintrodução silenciosa de complexidade não decidida durante M2 ou marcos posteriores. |
| **Evidência / Origem** | `HANDOFF_CLAUDE_CODE_V1.md` §5.2, §5.3, §19; `CLAUDE.md` (regras de engenharia e proibições); `docs/decisions.md` D08-B (§Temporalidade não representada no baseline); deliberação em Chat 03 e Chat 05B |
| **Data** | 2026-06-28 |
| **Responsável** | Pesquisador (Thiago Lopes) |

#### Relação com D08-B

Esta decisão formaliza, para o vetor de estado como um todo, a mesma distinção já registrada em D08-B (§Temporalidade não representada no baseline) para as intervenções: persistência mediada pelos estados existentes é compatível com o baseline; memória adicional não resumida em `x_t` exige nova formulação.

---

### D18 — Admissibilidade estrutural de `E` no M2-core

| Campo | Valor |
|-------|-------|
| **ID** | D18 |
| **Pergunta** | D01/D02/D16/D17 fixam `dim(c_t)=3` e `E∈R^{5×3}`, mas nenhuma decisão registra qual padrão de esparsidade ou sinal se aplica às entradas de `E` (análogo ao que D12 fez para `M` e D13 fez para `B`). Qual é a admissibilidade estrutural de `E` no M2-core? |
| **Bloqueia** | M2 (schema estrutural M2-P1) |
| **Status** | DECIDED |
| **Decisão** | `E` tem shape `(5,3)`, alinhada a `c_t = [S_t, Caff_t, Alc_t]^T` (D01, D16). No M2-core inicial, as 15 entradas de `E` são todas estruturalmente admissíveis (nenhuma é fixada em zero) e não há restrição de sinal declarada nesta etapa. Nenhum valor numérico de `E` é definido por esta decisão. Restrições futuras de esparsidade ou sinal em `E` exigem nova decisão registrada, no mesmo formato de D12/D13. |
| **Justificativa** | Ausência de decisão prévia sobre a estrutura de `E` criaria risco de o schema estrutural (M2-P1) codificar esparsidade ou sinal como escolha implícita de implementação, não como decisão científica registrada. Declarar `E` integralmente livre e sem sinal restrito nesta etapa evita inventar um padrão de esparsidade não fundamentado, sem impedir que uma decisão futura o restrinja. Esta decisão não afirma causalidade neurobiológica nem efeito clínico estimado de nenhum componente de `c_t` sobre `x_t`; registra apenas admissibilidade estrutural. |
| **Evidência / Origem** | `docs/decisions.md` D01, D02, D12, D13, D16, D17; instrução explícita do pesquisador em 2026-07-09 |
| **Data** | 2026-07-09 |
| **Responsável** | Pesquisador (Thiago Lopes) |

Classe epistêmica: proposta operacional (admissibilidade estrutural default de `E`; magnitudes e eventuais restrições futuras permanecem em aberto).

---

### D19 — Política de saída de domínio em trajetórias futuras

| Campo | Valor |
|-------|-------|
| **ID** | D19 |
| **Pergunta** | O que uma trajetória futura deve fazer quando `x_t` ou `x_next` sai do domínio admissível `X=[0,1]^5` (D07)? |
| **Bloqueia** | M3 (simulação de trajetória) |
| **Status** | DECIDED |
| **Decisão** | A função de um passo (`transition` / `validated_transition`) permanece inalterada: não impõe domínio sobre `x_next`, que continua sendo retornado exatamente como produzido pela transição linear (M2-P3). Em futuras simulações de trajetória, se algum `x_t` ou `x_next` sair de `[0,1]^5`, isso deve ser detectado explicitamente como violação de domínio da trajetória. Não haverá clipping, projeção, saturação, truncamento automático, normalização ou correção automática, em nenhuma etapa. A política inicial para trajetórias é "fail-fast / invalid trajectory": a trajetória deve ser marcada como não admissível clinicamente ou interrompida, conforme decisão de implementação futura a ser tomada no marco em que a simulação de trajetória for de fato construída. Esta decisão não escolhe valores de `M`/`B`/`E`, não cria simulação, não altera a matemática da transição de um passo e não afirma validade clínica. |
| **Justificativa** | D07 já define `X=[0,1]^5` como região admissível e proíbe correção automática ao nível do passo único; D17 fixa o baseline como Markoviano de primeira ordem sem não linearidades. Sem D19, a primeira implementação de simulação de trajetória (M3) correria o risco de introduzir clipping ou saturação implícita como decisão de engenharia não registrada, o que seria uma não linearidade silenciosa vedada por D17 e uma correção automática vedada por D07. Registrar "fail-fast / invalid trajectory" como política inicial mantém a trajetória fiel à dinâmica linear decidida, tornando visível — em vez de mascarar — qualquer instabilidade ou parametrização inválida de `M`/`B`/`E`. |
| **Evidência / Origem** | `docs/decisions.md` D07 (2026-06-30), D17 (2026-06-28); `src/dynpsy/m2/validated_transition.py` (M2-P3); instrução explícita do pesquisador em 2026-07-09 |
| **Data** | 2026-07-09 |
| **Responsável** | Pesquisador (Thiago Lopes) |

Classe epistêmica: proposta operacional (semântica futura de saída do domínio admissível em nível de trajetória; mecanismo de implementação exato diferido para o marco de simulação).

---

### D20 — Protocolo de matrizes candidatas M/B/E

| Campo | Valor |
|-------|-------|
| **ID** | D20 |
| **Pergunta** | Como uma instância numérica candidata de `M`, `B` e `E` deve ser proposta, registrada, classificada e validada antes de qualquer uso técnico em transição ou simulação? |
| **Bloqueia** | M3 (primeira simulação de trajetória com matrizes numéricas) |
| **Status** | DECIDED |
| **Decisão** | Define-se o protocolo de matrizes candidatas de `M`, `B` e `E`, aplicável a partir do momento em que qualquer instância numérica for proposta para uso técnico. Nenhum valor numérico é escolhido por esta decisão. |
| **Justificativa** | D12/D13/D18 definem admissibilidade estrutural e D19 define a semântica de saída de domínio em trajetória, mas nenhuma decisão prévia define como uma instância numérica concreta de `M`/`B`/`E` deve ser proposta, documentada e classificada epistemicamente antes de ser usada tecnicamente. Sem esse protocolo, a primeira introdução de valores numéricos (em M3 ou etapa equivalente) correria o risco de ocorrer sem registro de origem, classe epistêmica ou status de validação, violando a regra de engenharia de registrar configuração, proveniência e status (`CLAUDE.md`) e a proibição de fabricar resultados ou afirmar validação clínica prematura. |
| **Evidência / Origem** | `docs/decisions.md` D12, D13, D18, D19; `src/dynpsy/m2/candidates.py` (`validate_m_candidate`, `validate_b_candidate`, `validate_e_candidate`, M2-P2); `src/dynpsy/m2/validated_transition.py` (M2-P3); `CLAUDE.md` (regras de engenharia); instrução explícita do pesquisador em 2026-07-09 |
| **Data** | 2026-07-09 |
| **Responsável** | Pesquisador (Thiago Lopes) |

#### Definição

Uma **matriz candidata** é uma instância numérica de `M`, `B` ou `E` destinada a uso técnico futuro em transição (`validated_transition`) ou simulação, sempre posterior às validações estruturais (D12/D13/D18) e à política de domínio (D19).

#### Registro obrigatório

Toda matriz candidata deve ser registrada com, no mínimo:

1. identificador;
2. finalidade;
3. origem;
4. classe epistêmica;
5. data;
6. autor/responsável;
7. versão/commit do repositório;
8. justificativa breve;
9. status de validação.

Esta decisão não define o formato de arquivo, esquema ou local de armazenamento desse registro — isso permanece como detalhe de implementação futura.

#### Classes epistêmicas permitidas

1. fixture técnica;
2. matriz sintética exploratória;
3. matriz informada por literatura;
4. matriz calibrada/estimada;
5. matriz clinicamente validada.

#### Restrições por classe no estágio atual

- No estágio atual, apenas **fixtures técnicas** e **matrizes sintéticas exploratórias** podem existir.
- Matrizes **informadas por literatura** exigem revisão dirigida posterior, ainda não realizada.
- Matrizes **calibradas/estimadas** exigem dados, ainda não disponíveis/utilizados.
- Matrizes **clinicamente validadas** não podem ser afirmadas neste estágio.

#### Validações obrigatórias

Toda matriz candidata deve passar por:

1. `validate_m_candidate`, `validate_b_candidate`, `validate_e_candidate` (D12/D13/D18, M2-P2);
2. `validated_transition`, quando usada em um passo de transição (M2-P3);
3. a política D19, quando usada em trajetória (detecção explícita de saída de `[0,1]^5`; sem clipping/projeção/saturação/correção automática).

#### Interpretação — o que a existência de uma matriz candidata não implica

A existência de uma matriz candidata, em qualquer classe, **não implica**:

- validade clínica;
- causalidade neurobiológica;
- eficácia terapêutica;
- recomendação assistencial;
- calibração empírica;
- estimação individual;
- modelo mecanístico cerebral.

#### Proibições desta decisão

Esta decisão:

- não escolhe valores de `M`/`B`/`E`;
- não cria simulação;
- não cria cenário clínico;
- não afirma validação clínica de nenhuma matriz;
- não reabre D01–D19.

Classe epistêmica: proposta operacional (protocolo de registro e classificação de matrizes candidatas; nenhum valor numérico definido, nenhuma matriz criada).

---

### D21 — NumPy como dependência científica fundacional mínima

| Campo | Valor |
|-------|-------|
| **ID** | D21 |
| **Pergunta** | A auditoria de observabilidade e condicionamento do M2-core (posto numérico, valores singulares, SVD, número de condição) exige álgebra linear numérica que D14 explicitamente excluiu de M1. NumPy deve ser adicionado como dependência de produção para viabilizar essa auditoria? |
| **Bloqueia** | — (habilita a auditoria de observabilidade; não bloqueia nenhum marco) |
| **Status** | DECIDED |
| **Decisão** | NumPy (`numpy>=1.26`) é adicionado como dependência de produção mínima em `pyproject.toml` e `requirements-dev.lock`, exclusivamente para viabilizar operações de álgebra linear numérica (construção matricial, potências de matriz, SVD, posto numérico, valores singulares, número de condição) em `src/dynpsy/observability/`. SciPy, pandas e scikit-learn permanecem fora do projeto — não foram adicionadas nesta decisão. `src/dynpsy/m2/*` e `src/dynpsy/observation/` (exceto pela extração interna de `channel_eta`, sem mudança matemática) não usam NumPy. |
| **Justificativa** | D14 (2026-06-28) restringiu M1 a `pydantic`/`PyYAML`, diferindo dependências científicas para o marco em que fossem efetivamente necessárias. Posto numérico, valores singulares e número de condição são operações centrais de álgebra linear numérica; reimplementá-las em Python puro (e.g. autovalores/SVD por métodos iterativos artesanais) introduziria risco desnecessário de erro numérico e um "black box" não comparado, o que `CLAUDE.md` desaconselha. NumPy é amplamente validado, terá reutilização direta em etapas futuras de observabilidade, identificabilidade e estimação, e a exclusão de SciPy/pandas/scikit-learn preserva a introdução mínima e incremental de dependências já estabelecida por D14. Autorização explícita do pesquisador em 2026-07-11. |
| **Evidência / Origem** | `docs/decisions.md` D14 (2026-06-28); `requirements-dev.lock` (nota histórica "Dependências científicas... NÃO estão incluídas"); instrução explícita do pesquisador em 2026-07-11 |
| **Data** | 2026-07-11 |
| **Responsável** | Pesquisador (Thiago Lopes) |

Classe epistêmica: decisão de infraestrutura/reprodutibilidade (dependência de produção), não decisão científica sobre `M`, `B`, `E`, ou qualquer canal observacional.

---

### D22 — Observabilidade/condicionamento do M2-core e âncora de escala para canais ordinais

| Campo | Valor |
|-------|-------|
| **ID** | D22 |
| **Pergunta** | O que a auditoria numérica de observabilidade, condicionamento e informação ordinal local (sobre a matriz candidata SYN-001 e o canal `SYN_OBS_001`) estabelece, e que consequência mínima isso tem para o desenho de baterias observacionais e para uma futura ancoragem de escala antes de estimação conjunta? |
| **Bloqueia** | — (registro de resultado de auditoria; não bloqueia nem inicia nenhum marco) |
| **Status** | DECIDED |
| **Decisão** | Sobre a matriz candidata sintética exploratória SYN-001 (D20): (1) uma bateria `T-only` (`C=[1,0,0,0,0]`) possui posto observável exatamente 1 em todos os horizontes testados, sob a estrutura esparsa de `A` fixada por D12 — mede apenas `T`. (2) Uma bateria `F-only` (`C=[0,0,0,0,1]`) pode ter posto numérico completo (5) em SYN-001, mas é inaceitável como bateria única de observação: seu número de condição observável é da ordem de `10^5`-`10^6`, tornando a reconstrução de `x_0` extremamente sensível a ruído — posto completo não implica reconstrução robusta. (3) A regra de que os estados ancestrais de um nó no grafo de acoplamento de `A` (D12) são estruturalmente observáveis a partir dele é uma condição estrutural/genérica, necessária mas não suficiente: autovalores repetidos (SYN-001 tem `A_11=A_44=0.70`) combinados com o cancelamento de uma aresta direta (`A_41`, T→V) produzem perda de posto (5→4) exatamente no autovalor repetido, mesmo com um caminho estrutural indireto (T→A→F) preservado — a regra por ancestrais deve sempre ser seguida por verificação numérica explícita, nunca tratada como teorema absoluto. (4) Uma bateria canônica sintética candidata para experimentos futuros de observabilidade é composta por cinco direções puras de observação, uma por estado (`C=I_5`, isto é, um canal por componente de `x_t`); esta é uma candidata técnica exploratória, não um instrumento clínico. (5) Antes de qualquer estimação conjunta futura de parâmetros de canais ordinais, cada estado deve ser ancorado por uma carga pura, fixa, conhecida e não nula (`a_k` com exatamente uma entrada não nula por estado-âncora), servindo como âncora de escala; essa carga não precisa ser necessariamente igual a 1. (6) `SYN_OBS_001` permanece inalterado por esta decisão. (7) Esta decisão não altera `src/dynpsy/m2/*`, não inicia estimação, e não substitui a verificação numérica de conditioning/posto para nenhuma parametrização futura. |
| **Justificativa** | A auditoria em `src/dynpsy/observability/matrix.py` e `notebooks/04_observability_conditioning_ordinal_information.ipynb` computou posto numérico, valores singulares, número de condição e o teste PBH sobre `(M_SYN-001, C)` para `C` igual a T-only, F-only e `I_5`, além da informação de Fisher local do Ordered Logit (`ordered_logit_fisher_information`, D04) ao longo da trajetória já usada no notebook 03. Os resultados numéricos reproduzem integralmente a auditoria externa que motivou esta rodada: T-only com posto 1; F-only com posto 5 e condicionamento pobre (~10^5-10^6); sensibilidade do posto de F-only ao zerar `A_41` (posto 5→4, PBH falha exatamente em `lambda=0.70`); `C_full=I_5` com posto 5 e condicionamento ideal (`cond=1`) em `t=0`. Registrar essas conclusões evita que "posto completo" ou "observável por ancestrais" sejam tratados implicitamente como suficientes para qualquer parametrização futura, e formaliza a necessidade de uma âncora de escala fixa e conhecida antes de qualquer estimação conjunta futura (sem a qual a escala de `a_k`/`b_k` de cada canal seria indeterminada). |
| **Evidência / Origem** | `docs/candidate_matrices/SYN-001.md` (D20); `docs/decisions.md` D12 (estrutura de `A`), D18 (estrutura de `E`), D04 (Ordered Logit); `src/dynpsy/observability/matrix.py`; `src/dynpsy/observation/ordinal_logit.py` (`ordered_logit_fisher_information`); `notebooks/04_observability_conditioning_ordinal_information.ipynb`; auditoria externa (Fable 5) referida na instrução do pesquisador em 2026-07-11 |
| **Data** | 2026-07-11 |
| **Responsável** | Pesquisador (Thiago Lopes) |

Classe epistêmica: fato de simulação (resultados numéricos reproduzidos sobre SYN-001/SYN_OBS_001) e proposta operacional (regra de âncora de escala fixa e não nula por estado para estimação futura). Não constitui validação clínica, causalidade neurobiológica, nem início de estimação (M2-core, D20).

---

### D23 — Primeira camada estocástica observacional: amostragem, log-verossimilhança ordinal e recuperação (Gate 2)

| Campo | Valor |
|-------|-------|
| **ID** | D23 |
| **Pergunta** | Com o kernel Ordered Logit (D04) e o canal sintético `SYN_OBS_001` já implementados, é possível (1) amostrar respostas categóricas de forma reprodutível a partir de um `Generator` explícito, (2) calcular log-verossimilhança ordinal numericamente estável, e (3) recuperar `T_0` (com dinâmica conhecida) e `a_T`/limiares (com estados conhecidos) por máxima verossimilhança, incluindo a confirmação empírica de que a excitação do desenho observacional afeta a identificabilidade dos limiares superiores? |
| **Bloqueia** | — (registro de resultado de gate; habilita M4 quando formalmente autorizado, não o inicia) |
| **Status** | DECIDED |
| **Decisão** | Adiciona-se a primeira camada estocástica observacional do projeto: (1) `sample_ordered_logit`/`sample_ordered_logit_trajectory` (`src/dynpsy/observation/sampling.py`) amostram categorias a partir das probabilidades já existentes do kernel Ordered Logit, exigindo em toda chamada um `numpy.random.Generator` fornecido explicitamente pelo chamador — nenhuma criação interna de `default_rng()`, nenhuma semente global, nenhum uso de `random` da biblioteca padrão. (2) `ordered_logit_log_probabilities` (`src/dynpsy/observation/ordinal_logit.py`) e `log_likelihood`/`log_likelihood_contributions`/`observation_log_likelihood` (`src/dynpsy/observation/likelihood.py`) calculam log-probabilidades e log-verossimilhança ordinal por identidades log-sigmoid/log-1-menos-exp numericamente estáveis, verificadas em toda a faixa de `eta` testada (`-1000` a `1000`), sem NaN e com log-soma-exp aproximadamente zero. (3) Dois experimentos de recuperação sobre os fixtures já registrados (`SYN-001`, D20; `SYN_OBS_001`, D04), implementados em `src/dynpsy/experiments/`: E1 recupera apenas `T_0` com dinâmica conhecida (`A_0, D_0, V_0, F_0` fixos somente para gerar a trajetória, nunca estimados), confirmando numericamente (diferença de log-verossimilhança exatamente `0.0`, dentro da tolerância de `1e-12` fixada a priori) que a log-verossimilhança do canal T-only é invariante a `A_0, D_0, V_0, F_0` (confirmação empírica de D22); com `N=50` réplicas, viés `+0.0048` e RMSE `0.0416`; com `N=500` réplicas, viés `-0.0021` e RMSE `0.0084` — RMSE menor com `N` maior, sem viés sistemático material. E2 recupera conjuntamente `a_T>0` e os quatro limiares (com `b=0`, sem intercepto, sinal de `a_T` conhecido a priori) por máxima verossimilhança, usando a reparametrização irrestrita `a_T=exp(alpha)`, `tau_1=gamma_1`, `tau_j=tau_{j-1}+softplus(delta_j)`, ajustada via `scipy.optimize.minimize` (`L-BFGS-B`) a partir de pontos iniciais fixos e determinísticos; sob um desenho rico (grade de `T` cobrindo `eta=4T` em `[0,4]`, 21 pontos x 120 réplicas por ponto, 20 sementes fixas), a taxa de convergência é 100%, o erro relativo mediano de `a_T` é `3.25%` (`<5%`) e o erro absoluto mediano de cada limiar é `0.043/0.077/0.091/0.093` (todos `<0.10`) — os três critérios de aprovação preliminar fixados a priori são satisfeitos. Sob um desenho estreito comparável ao intervalo de `T` da trajetória O3 (`T` em `[0.065,0.50]`, mesmo `N` total), a recuperação de `a_T` é pior (erro relativo mediano `5.32%`) e `tau_3` é recuperado pior (`0.105` vs. `0.091` no desenho rico); a probabilidade verdadeira da categoria mais alta em `T=T_max` de cada desenho é `0.6225` (rico) contra `0.1824` (estreito), demonstrando estruturalmente que o desenho estreito nunca se aproxima da região em que a categoria mais alta domina — uma limitação de excitação, não apenas de tamanho amostral. |
| **Justificativa** | O gate exigia demonstrar, sem fabricar resultados, que (a) a camada estocástica observacional é implementável de forma reprodutível e auditável (RNG sempre explícito, nunca global); (b) a log-verossimilhança ordinal é numericamente estável nas mesmas condições extremas já exigidas do kernel de probabilidades (D04); (c) a assimetria de identificabilidade já prevista estruturalmente por D22 (T-only tem posto 1) se manifesta concretamente em um experimento de recuperação de `T_0`, não apenas em análise de posto/condicionamento; e (d) a excitação do desenho observacional — não somente `N` — determina a identificabilidade dos limiares de um canal ordinal, com relevância direta para o desenho de baterias observacionais futuras. Os tamanhos de grade/réplicas de E2 foram calibrados antes de fixar o desenho oficial, exatamente para que os critérios pré-especificados (não os próprios critérios) fossem atingíveis no desenho rico — nenhuma tolerância foi relaxada após a execução oficial. Nenhuma estimação de `M`, `B` ou `E` foi autorizada ou realizada nesta rodada. |
| **Evidência / Origem** | `docs/decisions.md` D04 (Ordered Logit), D20 (SYN-001), D22 (observabilidade e âncora de escala); `src/dynpsy/observation/{ordinal_logit,likelihood,sampling}.py`; `src/dynpsy/experiments/{synthetic_design,e1_t0_recovery,e2_observation_recovery}.py`; `notebooks/05_categorical_sampling_likelihood_recovery.ipynb`; `tests/unit/test_observation_{ordinal_logit,likelihood,sampling}.py`, `tests/unit/test_experiments_{e1,e2}.py`; instrução explícita do pesquisador em 2026-07-11 (Gate 2) |
| **Data** | 2026-07-11 |
| **Responsável** | Pesquisador (Thiago Lopes) |

Classe epistêmica: fato de simulação (valores numéricos de recuperação reproduzidos sobre `SYN-001`/`SYN_OBS_001` para os desenhos e sementes especificados) e proposta operacional (uso de `scipy.optimize` e da reparametrização irrestrita para estimação de canais ordinais). Não constitui validação clínica, causalidade neurobiológica, filtragem de estado geral, nem autorização para estimar `M`, `B` ou `E`.

**Atualização (2026-07-12) — correção metodológica: separação piloto/confirmatória de E2.** Uma auditoria dirigida identificou que os números de E2 originalmente registrados acima usavam `E2_SEEDS` (`0..19`) tanto para calibrar `grid_points`/`replicates_per_point` (testando `replicates_per_point` em `{40,80,100,120,150}`) quanto para reportar os critérios de aprovação — ou seja, `pilot_seeds` e `confirmatory_seeds` eram o mesmo conjunto (`set(pilot_seeds).isdisjoint(confirmatory_seeds)` era `False`), configurando contaminação do desenho pela mesma amostra usada para "confirmar" os critérios. Correção: `grid_points=21`, `replicates_per_point=120`, os intervalos rico/estreito, os pontos iniciais determinísticos, o algoritmo (`L-BFGS-B`) e os três critérios de aprovação permaneceram **exatamente congelados, sem nenhuma alteração**; apenas um novo conjunto de sementes **confirmatório**, `E2_CONFIRMATORY_SEEDS = (20,...,39)`, disjunto de `E2_SEEDS` (confirmado programaticamente), foi usado para reexecutar E2 rico e estreito uma única vez. Resultados confirmatórios (substituem os números de E2 acima como os oficialmente válidos): **desenho rico** — convergência `100%`, viés de `a_T` `-0.01261`, RMSE de `a_T` `0.14864`, erro relativo mediano de `a_T` `2.96%` (`<5%`), erro absoluto mediano dos limiares `tau_1..tau_4 = 0.0447/0.0604/0.0674/0.0525` (todos `<0.10`) — os três critérios de aprovação preliminar continuam satisfeitos sob a amostra confirmatória; **desenho estreito** — convergência `100%`, viés de `a_T` `+0.01533`, RMSE de `a_T` `0.32755`, erro relativo mediano de `a_T` `6.64%`, erro absoluto mediano dos limiares `0.0752/0.0718/0.0768/0.0719`. Adicionalmente, corrige-se a redação: a degradação de recuperação do desenho estreito é uma **degradação prática da informação e da recuperação** (dependente de excitação e de amostra, variável entre conjuntos de sementes — nesta reexecução confirmatória os quatro limiares degradam de forma relativamente uniforme, não concentrada em `tau_3`), e não uma "perda estrutural" ou "não-identificabilidade estrutural" — termo reservado à invariância exata e algébrica de E1 ao canal T-only (D22), que continua válida e não é afetada por esta correção. `E2_SEEDS` permanece no código como o conjunto piloto/histórico de calibração e não deve voltar a ser usado para reportar aprovação/reprovação. Nenhuma alteração foi feita a `grid_points`, `replicates_per_point`, aos desenhos rico/estreito, aos pontos iniciais, ao algoritmo ou aos critérios; nenhuma reabertura de D01–D22; nenhuma estimação de `M`, `B` ou `E`. Commit corretivo: ver `docs/handoff.md`.

#### Escopo desta decisão

Permanecem fora do escopo de D23:

- estimação de `M`, `B` ou `E` do M2-core;
- filtragem de estado geral (E1 recupera somente `T_0`; E2 recebe estados verdadeiros);
- ruído de processo;
- estimação de cargas sobre `A, D, V, F` (apenas a carga-âncora sobre `T` é estimada em E2, conforme D22);
- qualquer decisão terapêutica, de controle, ou clínica.

---

*Arquivo criado em 2026-06-28 para fechamento formal de M0. Nenhuma decisão científica foi tomada pelo agente.*
