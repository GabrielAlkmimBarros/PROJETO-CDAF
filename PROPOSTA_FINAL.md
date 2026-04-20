# Proposta Final — Artigo Científico
## Pitch-Controlled Expected Threat: Quantificando a Efetividade Defensiva Individual no Futebol

> **Projeto de Ciência de Dados Aplicada ao Futebol — UFMG**

---

## 1. Resumo Executivo

Este projeto propõe uma nova métrica para quantificar a **efetividade defensiva individual** no futebol, cruzando duas métricas estabelecidas que nunca foram combinadas na literatura:

- **Expected Threat (xT)** do adversário → mede o valor ofensivo gerado pelo ataque oponente (dados de evento)
- **Pitch Control (PC)** do defensor → mede a ocupação e controle espacial de cada jogador da defesa (dados de tracking)

A métrica resultante — **DEI (Defensive Effectiveness Index)** — mede quanto cada defensor é capaz de **suprimir a ameaça ofensiva adversária** por meio do seu controle espacial. Trata-se de um projeto de **construção de métrica (análise descritiva)**, não de predição ou classificação.

---

## 2. Pergunta de Pesquisa

> **"Como quantificar a efetividade defensiva individual no futebol, avaliando a capacidade de cada defensor em suprimir o valor ofensivo (xT) do adversário por meio do controle espacial (pitch control)?"**

### Hipóteses

| # | Hipótese |
|---|----------|
| H1 | Defensores mais eficazes mantêm alto pitch control nas zonas de alto xT, reduzindo as oportunidades ofensivas do adversário |
| H2 | A métrica proposta (DEI) correlaciona-se com indicadores de qualidade defensiva (gols sofridos, valor de mercado) |
| H3 | A fusão xT × PC supera cada componente isolado (demonstrado por ablação) |
| H4 | A métrica captura contribuições off-ball que métricas tradicionais não registram |

---

## 3. Contexto na Literatura

### 3.1 Artigos Baseline Analisados

| Artigo | Abordagem | Dados | Limitação que nosso trabalho endereça |
|--------|-----------|-------|---------------------------------------|
| **DAxT** (Merhej et al., 2021) | MLP prevê xT que tackle/interception impediu | Evento only | Sem contexto espacial (tracking). Os próprios autores sugerem usar pitch control como trabalho futuro |
| **DEFCON** (Kim et al., 2025) | GAT estima ΔEPV por defensor | Evento + Tracking | Complexo (requer GNNs), menos interpretável |
| **CDHMM** (Groom et al., 2026) | HMM infere roles defensivos em escanteios | Tracking | Limitado a set pieces. Sugere usar xT como output |
| **Player Chemistry** (Bransen & Van Haaren, 2020) | Química defensiva entre pares via VAEP | Evento only | Foco em pares, não individual; sem tracking |
| **VAEP** (Decroos et al., 2019) | Valoração de ações on-ball (P(score) - P(concede)) | Evento only | Só avalia on-ball. Autores citam posicionamento off-ball como limitação central |
| **EPV** (Fernández et al., 2021) | Decomposição do EPV em superfícies espaciais | Evento + Tracking | Foco em vantagem ofensiva off-ball. Nós faremos a "supressão" defensiva off-ball |

### 3.2 Gap Identificado

**Nenhum trabalho na literatura cruza explicitamente xT com pitch control para avaliação defensiva individual.**

Nosso posicionamento:

```
Complexidade:    Simples ←──────────── DEI ────────────→ Complexo
                 DAxT     Player Chem.  ▲    CDHMM      DEFCON
                 (evento)              │    (set piece)  (GAT+EPV)
                                       │
                              Interpretável + Espacial + Open play
```

---

## 4. Dados Disponíveis

| Tipo | Liga | Temporadas | Provider | Ferramenta |
|------|------|------------|----------|------------|
| **Tracking** | Premier League | 4 temporadas | PFF FC (30fps) | Gandula (S3) |
| **Tracking** | Bundesliga | 1 temporada | PFF FC | Gandula |
| **Evento** | Premier League | 4 temporadas | Gradient v2.6 | Gandula |
| **Evento** | Bundesliga | 2 temporadas | Gradient v2.6 | Gandula |

**Foco:** Premier League (maior volume e sobreposição entre tracking e evento).

**Biblioteca principal:** Gandula (SALab/UFMG) — sincronização tracking↔evento, pitch control, velocidade/aceleração, visualizações.

---

## 5. Metodologia

### 5.1 Natureza do Projeto

| Aspecto | Definição |
|---------|-----------|
| **Tipo de análise** | Construção de métrica / análise descritiva |
| **NÃO é** | Predição (não prevemos o futuro) nem classificação (não categorizamos) |
| **Modelos usados** | Cadeia de Markov (xT) e modelo físico de influência (Pitch Control) — ambos analíticos, sem treinamento de ML |
| **Contribuição** | A fusão matemática de xT × PC é original |

### 5.2 Pipeline Completo

```
┌─────────────────────────────────────────────────────────────────────┐
│                        PIPELINE DEI                                 │
│                                                                     │
│  ① DADOS                                                           │
│  ┌──────────┐   ┌──────────┐                                      │
│  │ Tracking │   │ Eventos  │                                       │
│  │ PFF/S3   │   │ Gradient │                                       │
│  └────┬─────┘   └────┬─────┘                                      │
│       │              │                                              │
│       ▼              ▼                                              │
│  ② PRÉ-PROCESSAMENTO (Gandula)                                    │
│  ┌──────────────────────────┐                                      │
│  │ • Sincronização temporal │                                      │
│  │ • Velocidade/aceleração  │                                      │
│  │ • Normalização coords    │                                      │
│  └────────────┬─────────────┘                                      │
│               │                                                     │
│       ┌───────┴───────┐                                            │
│       ▼               ▼                                            │
│  ③ MODELOS BASE                                                    │
│  ┌───────────┐  ┌──────────────┐                                   │
│  │ xT        │  │ Pitch Control│                                   │
│  │ (Markov)  │  │ (Gandula)    │                                   │
│  │ Grid M×N  │  │ Por jogador  │                                   │
│  │           │  │              │                                   │
│  │ Input:    │  │ Input:       │                                   │
│  │ Eventos   │  │ Tracking     │                                   │
│  │           │  │ (pos + vel)  │                                   │
│  │ Output:   │  │ Output:      │                                   │
│  │ xT(x,y)  │  │ PC_j(x,y,t) │                                   │
│  └─────┬─────┘  └──────┬──────┘                                   │
│        │               │                                            │
│        ▼               ▼                                            │
│  ④ SEGMENTAÇÃO + FUSÃO (Contribuição Original)                     │
│  ┌──────────────────────────────────────────┐                      │
│  │                                          │                      │
│  │  a) Segmentar em Possession Chains       │                      │
│  │  b) Filtrar por ΔxT > τ → SOAs          │                      │
│  │  c) Para cada SOA:                       │                      │
│  │     PC_xT(x,y,t) = xT(x,y) × PC_atk    │                      │
│  │     Resp_j = PC_def_j / Σ PC_def         │                      │
│  │  d) DEI_j = -Σ ΔPC_xT × Resp_j × w(t)  │                      │
│  │                                          │                      │
│  └──────────────────┬───────────────────────┘                      │
│                     │                                               │
│                     ▼                                               │
│  ⑤ VALIDAÇÃO                                                       │
│  ┌──────────────────────────────────────────┐                      │
│  │ Face validity → Correlações → Ablação    │                      │
│  │ → Consistência → Discriminação → Predição│                      │
│  └──────────────────────────────────────────┘                      │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### 5.3 Etapa ③ — Modelos Base

#### Expected Threat (xT) — Do Adversário

O xT mede a ameaça ofensiva de cada zona do campo. Calculado via cadeia de Markov iterativa a partir dos dados de evento:

```
xT(x,y) = s(x,y) × g(x,y) + m(x,y) × Σ_z T(x,y→z) × xT(z)
```

- `s(x,y)` = fração de vezes que jogadores chutam da zona (x,y)
- `g(x,y)` = probabilidade de gol dado um chute dali (xG)
- `m(x,y)` = fração de vezes que movem a bola (= 1 - s)
- `T(x,y→z)` = probabilidade de transição para zona z

Grid: 16×12 (padrão). Convergência iterativa (~40 iterações).

**Para cada ação ofensiva do adversário**, o ΔxT captura o quanto aquela ação aumentou/diminuiu a ameaça.

#### Pitch Control (PC) — Do Defensor

O PC modela a probabilidade de cada jogador/time controlar cada ponto do campo, dado posições e velocidades:

```
PC_j(x,y,t) ∈ [0,1]    — influência do defensor j no ponto (x,y) no instante t
```

Baseado em:
- Posição do jogador
- Velocidade e direção do movimento
- Tempo estimado para alcançar o ponto (x,y)

**Propriedade fundamental:** É decomponível por jogador — cada defensor tem sua contribuição individual ao PC total.

### 5.4 Etapa ④ — Segmentação e Fusão

#### a) Segmentação em Sequências Ofensivas Ameaçadoras (SOA)

```
1. Extrair possession chains do adversário (segmentação por eventos)
2. Calcular ΔxT acumulado de cada chain: ΣΔxT = Σ[xT(e_{i+1}) - xT(e_i)]
3. Filtrar: SOA se ΣΔxT > τ (threshold)
```

**Por que essa abordagem:**
- Possession chains = base sólida da literatura
- Filtro ΔxT = contribuição original, seleciona apenas sequências genuinamente ameaçadoras
- O threshold τ é estudado via análise de sensibilidade

#### b) Superfície PC-xT (Ameaça Controlada pelo Ataque)

Para cada frame de tracking durante uma SOA:

```
PC_xT_atk(x,y,t) = xT(x,y) × PC_ataque(x,y,t)
```

**Interpretação:** Valor alto → zona valiosa E controlada pelo ataque adversário. Valor baixo → zona segura OU controlada pela defesa.

#### c) Atribuição Individual (Responsabilidade Defensiva)

```
Resp_j(x,y,t) = I_j(x,y,t) / Σ_k I_k(x,y,t)    para k ∈ defensores
```

Onde `I_j` = influência individual do defensor j (do modelo de pitch control).

#### d) Métrica DEI — Defensive Effectiveness Index

**DEI Contínuo** (evolução ao longo da sequência):
```
DEI_cont_j(SOA) = - Σ_t [ΔPC_xT_atk(t)] × Resp_j(t) × w(t)
```
- Captura como o defensor influenciou a ameaça ao longo de toda a sequência
- `w(t)` = peso temporal (proximidade a eventos, criticidade do momento)
- DEI > 0 → defensor reduziu ameaça (bom)
- DEI < 0 → defensor permitiu crescimento de ameaça (ruim)

**DEI Discreto** (por ação ofensiva do adversário):
```
DEI_disc_j(e) = xT_adv(e) × (1 - PC_def_j_médio(loc(e), [t-Δ, t+Δ]))
```
- PC calculado como **média em janela temporal** (não frame único)
- Captura quanto de ameaça pontual "passou" pelo controle do defensor

**Agregações:**
```
DEI_j(jogo)      = Σ_SOAs DEI_j(SOA)
DEI_j(temporada) = Σ_jogos DEI_j(jogo)
DEI_j(por_90min) = DEI_j(temporada) / (minutos/90)
```

### 5.5 Decisões de Design Validadas

| Decisão | Escolha | Justificativa |
|---------|---------|---------------|
| Definição de momento ofensivo | Possession chain + filtro ΔxT (SOA) | Base sólida + filtro original |
| Temporalidade do PC | Integral sobre sequência (contínuo) + média em janela (discreto) | Evita problema do frame único |
| Unidade de análise | SOA (Sequência Ofensiva Ameaçadora) | Foca no que importa, ignora posses inofensivas |
| Tipo de projeto | Construção de métrica (descritivo) | Não requer ML, mais interpretável e reproduzível |
| Atribuição individual | Decomposição do pitch control por jogador | Já disponível no modelo de PC |
| Métricas complementares | DEI contínuo + DEI discreto | Captura dinâmica completa e momentos-chave |

---

## 6. Estratégia de Validação

### 6.1 Pirâmide — Do mais básico ao mais rigoroso

#### Nível 1 — Face Validity
- Ranquear defensores da PL por temporada
- Verificar se nomes reconhecidos (Van Dijk, Dias, Kanté) aparecem no topo
- Critério: "faz sentido?"

#### Nível 2 — Correlação com Outcomes

| Teste | X | Y | Expectativa |
|-------|---|---|-------------|
| 2a | DEI médio do time | Gols sofridos/jogo | r negativo |
| 2b | DEI médio do time | xGA/jogo | r negativo |
| 2c | DEI individual (top jogadores) | Valor de mercado | r > 0.3 |

#### Nível 3 — Ablação (A PROVA CENTRAL DO ARTIGO)

| Modelo | O que usa | O que testa |
|--------|-----------|-------------|
| **DEI completo** (PC-xT) | xT + Pitch Control | Proposta completa |
| **xT-only** (sem PC) | Só xT, atribuição igualitária | Sem contexto espacial |
| **PC-only** (sem xT) | Só PC, sem ponderar por valor | Sem ponderação de ameaça |
| **Métricas tradicionais** | Tackles + Interceptions / 90 | Baseline ingênuo |

**Critério de sucesso:** Correlação do DEI completo com outcomes > xT-only E > PC-only.

> Se isso funcionar, prova que a fusão é necessária e original → contribuição do artigo demonstrada.

#### Nível 4 — Consistência Temporal
- Correlação do DEI entre temporadas para jogadores que permaneceram no mesmo time
- Esperar r > 0.5

#### Nível 5 — Discriminação de Perfis
- DEI diferente por posição (CB vs FB vs CDM)
- Captura estilos defensivos distintos dentro da mesma posição

#### Nível 6 — Poder Preditivo (opcional)
- DEI(temporada T) prediz gols sofridos(temporada T+1)?

---

## 7. Estrutura do Artigo

```
1. Introduction
   - Importância da avaliação defensiva no futebol moderno
   - Limitações: métricas atuais focam em ataque ou são event-only
   - Contribuição: fusão inédita de xT (evento) × Pitch Control (tracking)

2. Related Work
   - Métricas ofensivas: xG, xT, VAEP, EPV
   - Avaliação defensiva: DAxT, DEFCON, CDHMM, Player Chemistry
   - Pitch Control e modelos espaciais
   - Gap: nenhum trabalho cruza xT com PC para defesa individual

3. Methodology
   3.1 Data — PL tracking (PFF) + events (Gradient), via Gandula
   3.2 Expected Threat Model — Cadeia de Markov
   3.3 Pitch Control Model — Campo de influência individual
   3.4 Offensive Sequence Detection (SOA) — Possession chains + ΔxT filter
   3.5 PC-xT Surface — Fusão espacial
   3.6 DEI — Defensive Effectiveness Index (contínuo + discreto)

4. Experimental Setup
   4.1 Dataset (temporadas, jogos, jogadores)
   4.2 Baselines e ablações
   4.3 Métricas de avaliação

5. Results
   5.1 DEI rankings e face validity
   5.2 Correlação com gols sofridos e valor de mercado
   5.3 Ablação: PC-xT vs xT-only vs PC-only
   5.4 Análise por posição
   5.5 Estudos de caso (jogadores específicos)
   5.6 Visualizações (heatmaps, timelines)

6. Discussion
   - O que o DEI captura que outras métricas não capturam
   - Limitações (coletivo vs individual, contexto tático)
   - Comparação com DAxT e DEFCON

7. Conclusion
   - Contribuições
   - Trabalho futuro (ghosting, ML, mais ligas)
```

---

## 8. Análises Potenciais para Enriquecer o Artigo

| Análise | O que mostra |
|---------|-------------|
| **Heatmap de DEI por zona** | Onde no campo cada defensor mais suprime ameaça |
| **Timeline de DEI no jogo** | Evolução da efetividade defensiva ao longo de 90 min |
| **DEI por fase** | Defesa posicionada vs. transição; 1ª vs. 2ª metade |
| **Ranking por temporada** | Top defensores da PL segundo DEI |
| **Pares defensivos** | Quais pares de zagueiros geram maior DEI combinado |
| **Impacto de substituições** | DEI antes vs. depois de subs |
| **Sensibilidade do τ** | Como o threshold de SOA afeta os resultados |

---

## 9. Cronograma

| Fase | Atividade | Duração |
|------|-----------|---------|
| 1 | Implementar xT a partir dos dados de evento | 1-2 semanas |
| 2 | Integrar Gandula: sync + pitch control | 1-2 semanas |
| 3 | Segmentação em SOAs (possession chains + ΔxT) | 1 semana |
| 4 | Fusão PC-xT e cálculo do DEI | 2 semanas |
| 5 | Validação (correlações, ablações, face validity) | 2 semanas |
| 6 | Análises complementares e visualizações | 1-2 semanas |
| 7 | Escrita do artigo | 2-3 semanas |
| **Total** | | **~10-14 semanas** |

---

## 10. Resumo Visual

```
         xT do ADVERSÁRIO              PC do DEFENSOR
         (o que ele gera)              (onde ele controla)
              │                              │
              │    Dados de Evento           │    Dados de Tracking
              │    (Gradient v2.6)           │    (PFF FC / 30fps)
              │                              │
              ▼                              ▼
        ┌───────────┐                 ┌──────────────┐
        │  Cadeia   │                 │   Campo de   │
        │  Markov   │                 │  Influência  │
        │ Grid M×N  │                 │  Individual  │
        └─────┬─────┘                 └──────┬───────┘
              │                              │
              │   xT(x,y)                   │  PC_j(x,y,t)
              │                              │
              └──────────┐    ┌──────────────┘
                         │    │
                         ▼    ▼
                  ┌──────────────────┐
                  │                  │
                  │   PC_xT Surface  │
                  │   = xT × PC_atk  │
                  │                  │
                  │   Atribuição:    │
                  │   Resp_j = PC_j  │
                  │   / Σ PC_def     │
                  │                  │
                  └────────┬─────────┘
                           │
                           ▼
                  ┌──────────────────┐
                  │                  │
                  │   DEI - Defensive│
                  │   Effectiveness  │
                  │   Index          │
                  │                  │
                  │  "Quanto o       │
                  │   defensor j     │
                  │   SUPRIMIU a     │
                  │   ameaça xT do   │
                  │   adversário via  │
                  │   controle        │
                  │   espacial"       │
                  │                  │
                  └──────────────────┘
```

---

## 11. Diferencial Científico

| O que torna este trabalho original |
|-------------------------------------|
| Primeira fusão explícita de xT com pitch control para defesa individual |
| Conceito de SOA (Sequência Ofensiva Ameaçadora) filtrada por ΔxT |
| Métricas complementares: DEI contínuo (off-ball) + DEI discreto (on-ball) |
| Abordagem descritiva — interpretável, reproduzível, sem caixa preta |
| Validação por ablação que demonstra a necessidade da fusão |
| 4 temporadas de Premier League com tracking real |
