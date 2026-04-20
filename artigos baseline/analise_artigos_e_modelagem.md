# Análise dos Artigos Baseline e Modelagem do Problema
## Ciência de Dados Aplicada ao Futebol — Efetividade Defensiva Individual

---

## 1. Mapa dos Artigos Baseline

### 1.1 Resumo Comparativo

| # | Artigo | Ano | Foco | Dados | Métrica-Chave | Modelo |
|---|--------|-----|------|-------|---------------|--------|
| 1 | **DAxT** — *What Happened Next?* (Merhej et al.) | 2021 | Valor de ações defensivas **on-ball** (tackles e interceptions) | Evento (StatsBomb, EPL 17/18–18/19) | DAxT = xT previsto que a ação impediu | MLP (Keras) prevê xT do próximo evento |
| 2 | **DEFCON** — *Better Prevent than Tackle* (Kim et al.) | 2025 | Contribuição defensiva individual **contínua** (on + off-ball) | Evento + Tracking (Eredivisie 23/24–24/25) | Crédito defensivo = ΔEPV por defensor | Graph Attention Networks (GAT) |
| 3 | **CDHMM** — *Off Ball Defensive Role and Performance* (Groom et al.) | 2026 | Avaliação off-ball em **bola parada** (escanteios) | Tracking (EPL, 4 temporadas) | Group Coverage Advantage (GCA) | Hidden Markov Model + GNN (GATv2) |
| 4 | **Player Chemistry** (Bransen & Van Haaren) | 2020 | Química ofensiva e defensiva entre **pares** de jogadores | Evento (106 competições) | Chemistry Score (off + def) | VAEP-based + grafos |
| 5 | **VAEP** — *Actions Speak Louder than Goals* (Decroos et al.) | 2019 | Valorização de **todas** as ações on-ball (ofensivas e defensivas) | Evento (Wyscout, várias ligas) | VAEP (Offensive e Defensive Value) | CatBoost prevendo P(score) e P(concede) |
| 6 | **EPV** — *A framework for instantaneous expected value* (Fernández et al.) | 2021 | Decomposição do Expected Possession Value em superfícies espaciais | Evento + Tracking (EPL) | EPV Contínuo, Superfícies de Passe | CNNs (SoccerMap), Redes rasas |

---

## 2. Análise Profunda de Cada Artigo

### 2.1 DAxT — Defensive Action Expected Threat

> [!IMPORTANT]
> Este é o artigo mais diretamente alinhado com a sua proposta, já que usa **xT** como métrica central para valorar ações defensivas.

**Ideia central:** Ao invés de avaliar o que uma ação defensiva *causou*, o modelo avalia o que ela **impediu** de acontecer. Treina-se uma rede neural para prever o xT da próxima ação dada uma sequência de eventos anteriores. Quando ocorre um tackle ou interception, a previsão do modelo é o "valor" daquela ação defensiva.

**Metodologia detalhada:**
1. Calcula o xT (grid 16×12 do campo, Cadeia de Markov iterativa) de cada ação
2. Extrai sequências de `a` ações consecutivas antes de cada evento
3. Treina MLP com `(xT₁, x₁, y₁, xT₂, x₂, y₂)` → prevê `xT₃` (o próximo)
4. O modelo é validado em dados de ataque (ações que realmente aconteceram)
5. Aplica o modelo em sequências que **precederam** tackles e interceptions
6. O xT previsto é o **DAxT** — quanto de ameaça aquela defesa neutralizou

**Resultados:**
- MAE = 0.015 (validação), MAE = 0.016 (teste)
- Ranking de defensores correlaciona com valor de mercado (r=0.533, p<0.001)
- Score final combina DAxT + Clearance xT + Pass xT

**Limitações reconhecidas (muito relevantes para seu trabalho):**
- ⚠️ **Não usa tracking data** — não captura contexto espacial (ex: 3v1 no meio-campo)
- ⚠️ Não avalia ações **off-ball** (posicionamento, pressing, cobertura)
- ⚠️ Os próprios autores sugerem que "future work should use tracking data and pitch control"

---

### 2.2 DEFCON — DEFensive CONtribution evaluator

> [!TIP]
> Este é o framework mais completo e sofisticado entre os artigos. Usa **evento + tracking** e Graph Neural Networks para creditar cada defensor continuamente.

**Ideia central:** Para cada situação de ataque, o modelo estima:
1. A **probabilidade de sucesso** de cada opção ofensiva (passe, drible, chute)
2. O **valor esperado** (EPV) de cada opção
3. A **responsabilidade** de cada defensor em impedir cada opção

O crédito defensivo é atribuído comparando o EPV **antes** e **depois** de cada ação — se o EPV do adversário caiu, os defensores responsáveis recebem crédito positivo.

**Diferenças-chave do DAxT:**
- Usa **Graph Attention Networks** para modelar relações espaciais entre todos os jogadores
- Trabalha com dados de **tracking + evento** simultaneamente
- Avalia **todas** as situações de ataque (não só tackles/interceptions)
- Atribui crédito a defensores mesmo quando **nada acontece** (off-ball)

**Validação:** Créditos agregados têm correlação forte com valores de mercado.

---

### 2.3 CDHMM — Off Ball Defensive Role and Performance

> [!NOTE]
> Artigo mais recente e metodologicamente inovador. Foco restrito a **escanteios**, mas com framework generalizável.

**Ideia central:** Usa um Hidden Markov Model com covariáveis para inferir automaticamente (sem labels) se cada defensor está fazendo **marcação individual** ou **marcação zonal** em cada frame dos dados de tracking.

**Contribuições relevantes para seu trabalho:**
1. **Atribuição de crédito defensivo baseada em roles**: Ao invés de tratar todos os defensores igualmente, usa os roles inferidos para "pesar" a contribuição
2. **Ghosting condicional**: Gera posições contrafactuais ("fantasma") para comparar o que o defensor fez vs. o que um defensor médio **naquele mesmo role** faria
3. **Group Coverage Advantage (GCA)**: Mede se a posição real do defensor é melhor que a melhor opção contrafactual de marcação

**Limitação relevante:** Testado apenas em escanteios (set pieces), não em jogo aberto (open play).

**Insight do artigo para sua proposta:** Os autores mencionam explicitamente que métricas similares poderiam ser definidas substituindo o modelo de recepção de passe por um modelo de **Expected Threat** — exatamente o que você propõe!

---

### 2.4 Player Chemistry

**Ideia central:** Mede a "química" ofensiva e defensiva entre pares de jogadores usando a framework VAEP. A química defensiva mede o desempenho conjunto de dois jogadores em evitar que o adversário marque.

**Relevância para seu trabalho:**
- Mostra que a avaliação defensiva pode ser decomposta em **pares** de jogadores
- Usa VAEP como base (variação de probabilidade de gol/conceder)
- Menos relevante diretamente para sua proposta (foco em pares, não individual; não usa tracking)

---

### 2.5 VAEP — Actions Speak Louder than Goals

> [!IMPORTANT]
> Este artigo introduz o VAEP, métrica fundamental para avaliação de eventos on-ball, e reforça o GAP que a sua proposta de Pitch Control ataca perfeitamente!

**Ideia central:** Avalia qualquer ação on-ball calculando o impacto dela nas chances de marcar e de sofrer um gol a curto prazo (próximas 10 ações). A variação da probabilidade de sofrer gol ($\Delta P_{concedes}$) define o "Defensive Value" da ação.

**Relevância para o seu projeto:**
- **Reforço metodológico do Gap:** Os próprios autores destacam como grande limitação da métrica: *"We only value on-the-ball actions... while defending is often more about preventing your opponent from gaining possession of the ball by clever positioning and anticipation"*. Isso legitima fortemente a sua decisão de usar Tracking Data (Pitch Control) para medir o trabalho sem bola!
- Fornece um baseline maduro (CatBoost com labels de gols futuros) para valorar eventos se você não quiser usar Cadeias de Markov puras para o seu xT.

---

### 2.6 EPV — Expected Possession Value Framework

> [!TIP]
> Artigo extremamente relevante por modelar o valor da posse de forma **contínua no espaço e tempo**, usando superfícies de probabilidade derivadas de tracking data.

**Ideia central:** Decompõe o valor esperado da posse (EPV) em subcomponentes (passes, conduções, chutes) usando tracking data para criar superfícies espaciais ("onde é mais valioso passar?").

**Relevância para o seu projeto:**
- **Base para a métrica PC-xT:** Eles usam conceitos como *Pitch Influence* e *Pitch Control* como variáveis espaciais fundamentais para suas redes neurais preditivas. 
- **Valorização Instantânea e Off-ball:** O EPV avalia a "off-ball advantage" para os atacantes (zonas de alto valor que recebem passes). O seu DEI faz o exato oposto: mede a "off-ball suppression" pelos defensores!
- **Dynamic Pressure Lines:** Introduz o conceito de linhas de pressão dinâmicas que pode enriquecer a modelagem de responsabilidade defensiva, embora o PC bruto já seja suficiente para uma primeira versão.

---

## 3. Mapeamento do Estado da Arte e GAPs

```mermaid
graph TD
    A["<b>Métricas Ofensivas</b><br>xG, xT, VAEP, EPV"] --> B["Bem estabelecidas<br>✅ Maduro"]
    C["<b>Defesa On-Ball</b><br>DAxT, VAEP defensivo"] --> D["Parcialmente resolvido<br>⚠️ Limitado a eventos"]
    E["<b>Defesa Off-Ball</b><br>Pitch Control, Ghosting"] --> F["Emergente<br>🔬 Em desenvolvimento"]
    G["<b>xT + Pitch Control<br>para Defesa Individual</b>"] --> H["🎯 SEU PROJETO<br>Gap identificado!"]
    
    A -.-> C
    A -.-> E
    C -.-> G
    E -.-> G
    
    style H fill:#2d8659,color:#fff,stroke:#1a5c3a,stroke-width:3px
    style G fill:#1a5c3a,color:#fff
```

### Gaps identificados na literatura:

| Gap | Descrição | Sua oportunidade |
|-----|-----------|------------------|
| **G1** | DAxT usa só eventos, não captura contexto espacial | Adicionar pitch control como contexto |
| **G2** | DEFCON usa EPV completo mas requer infraestrutura complexa (GAT) | Sua proposta com xT+PC é mais simples e interpretável |
| **G3** | CDHMM é limitado a set pieces | Expandir para open play |
| **G4** | Nenhum artigo cruza explicitamente **xT** com **pitch control** para defesa | Este é o seu diferencial! |
| **G5** | Poucos modelos quantificam "quanto valor ofensivo o defensor permitiu" | Sua pergunta de pesquisa ataca isso diretamente |

---

## 4. Modelagem do Problema

### 4.1 Pergunta de Pesquisa (refinada)

> **"Como quantificar a efetividade defensiva individual no futebol, medindo a capacidade de cada defensor em reduzir a ameaça ofensiva (xT) do adversário, condicionada ao controle espacial (pitch control) derivado de dados de tracking?"**

### 4.2 Formalização Matemática

#### Definições base:

- **xT(x,y)**: Expected Threat na posição (x,y) — obtido via dados de evento (cadeia de Markov, grid 16×12)
- **PC(x,y,t)**: Pitch Control na posição (x,y) no instante t — obtido via dados de tracking (modelo de Fernández-Bornn ou Spearman)
- **PC_def_j(x,y,t)**: Contribuição individual do defensor j ao pitch control em (x,y,t)

#### Métrica proposta: **xT Concedido Controlado (xTCC)**

A ideia central é: para cada ação ofensiva do adversário, quantificar quanto de Expected Threat foi "concedido" por cada defensor, ponderado pelo controle que ele tinha daquela zona.

```
xTCC_j(e) = xT(e) × (1 - PC_def_j(loc(e), t(e)))
```

Onde:
- `e` é uma ação ofensiva do adversário (passe, drible, chute)
- `xT(e)` é o Expected Threat da ação
- `PC_def_j(loc(e), t(e))` é o pitch control do defensor j na localização da ação no momento da ação
- `(1 - PC_def_j)` captura o "quanto o defensor FALHOU em controlar aquela zona"

#### Interpretação:
- **xTCC alto** → o defensor permitiu ameaça em zona que deveria ter controlado
- **xTCC baixo** → ou a ação não foi ameaçadora, ou o defensor estava controlando a zona
- **Agregado por jogo**: `xTCC_total_j = Σ xTCC_j(e)` para todas as ações ofensivas do adversário

#### Variação sofisticada: **ΔxT defensivo**

```
ΔxT_def_j(e) = [xT(e_after) - xT(e_before)] × Responsibility_j(e)
```

Onde `Responsibility_j` pode ser definida como a fração de pitch control que o defensor j detém na zona do evento.

### 4.3 Abordagens alternativas a considerar

#### Abordagem A: xT Permitido Ponderado por Pitch Control (mais simples)
```
DEI_j = Σ_e xT(e) × w_j(e)    onde w_j(e) = (1 - PC_j(loc(e), t(e)))
```
- **Prós**: Simples, interpretável, direto
- **Contras**: Não captura causalidade, pode penalizar defensores de times que sofrem mais ataques

#### Abordagem B: Δ Pitch-Controlled xT (intermediária)
```
PC-xT(x,y,t) = xT(x,y) × PC_ataque(x,y,t)

DEI_j = Σ_t [PC-xT(t+1) - PC-xT(t)] atribuído a j
```
- **Prós**: Combina as duas métricas naturalmente, evolução temporal
- **Contras**: Atribuição individual requer decomposição do pitch control

#### Abordagem C: Contrafactual com Ghosting (mais complexa)
```
DEI_j = Σ_e [xT(e|com_j) - xT(e|ghost_j)] × PC_responsabilidade_j
```
- **Prós**: Captura o impacto causal do defensor
- **Contras**: Requer modelo de ghosting, computacionalmente caro

> [!TIP]
> **Recomendação**: Comece com a **Abordagem B** como baseline, que é elegante e factível. Se der tempo, explore a **Abordagem C** como extensão.

---

## 5. Pipeline Proposto

```mermaid
flowchart LR
    subgraph INPUT ["1. Dados"]
        ED["Dados de Evento<br>(StatsBomb/Wyscout)"]
        TD["Dados de Tracking<br>(SkillCorner/TRACAB)"]
    end

    subgraph SYNC ["2. Sincronização"]
        KL["kloppy / databallpy<br>Alinhamento temporal"]
    end

    subgraph MODELS ["3. Modelos Base"]
        XT["Modelo xT<br>(Cadeia de Markov<br>Grid 16×12)"]
        PC["Modelo Pitch Control<br>(Fernández-Bornn /<br>Spearman)"]
    end

    subgraph FUSION ["4. Fusão"]
        F1["PC-xT Surface:<br>xT(x,y) × PC_atk(x,y,t)"]
        F2["Responsabilidade<br>individual por zona"]
    end

    subgraph METRIC ["5. Métrica Final"]
        DEI["<b>Defensive Effectiveness<br>Index (DEI)</b><br>Por jogador, por jogo"]
    end

    subgraph VALIDATION ["6. Validação"]
        V1["Correlação com<br>valor de mercado"]
        V2["Ranking vs. experts"]
        V3["Correlação com<br>resultados defensivos"]
    end

    ED --> KL
    TD --> KL
    KL --> XT
    KL --> PC
    ED --> XT
    TD --> PC
    XT --> F1
    PC --> F1
    PC --> F2
    F1 --> DEI
    F2 --> DEI
    DEI --> V1
    DEI --> V2
    DEI --> V3

    style DEI fill:#2d8659,color:#fff,stroke:#1a5c3a,stroke-width:3px
```

### 5.1 Detalhamento de cada etapa

#### Etapa 1 — Dados
- **Evento**: StatsBomb open data (gratuito) ou Wyscout
- **Tracking**: SkillCorner (dados abertos para algumas competições) ou Metrica Sports (dados sintéticos para desenvolvimento)
- **Nota**: A biblioteca [Metrica Sports](https://github.com/metrica-sports/sample-data) oferece dados de tracking + evento sincronizados e gratuitos para prototipagem

#### Etapa 2 — Sincronização
- **kloppy**: Padroniza formatos de diferentes providers
- **databallpy**: Sincroniza timestamps de evento e tracking (usa Needleman-Wunsch)
- Alternativamente, usar dados já sincronizados (ex: Metrica Sports)

#### Etapa 3 — Modelos Base
- **xT**: Implementar o modelo de Karun Singh (Markov chain iterativa no grid do campo)
  - Grid 16×12 ou 12×8
  - Convergência em ~40 iterações
  - Output: valor de xT por zona

- **Pitch Control**: Implementar modelo de Spearman (2018) ou Fernández-Bornn (2018)
  - Cada jogador gera um campo de influência baseado em posição e velocidade
  - PC(x,y,t) ∈ [0,1] para cada ponto do campo
  - Decomponível por jogador: PC_j(x,y,t) = contribuição individual

#### Etapa 4 — Fusão (inovação principal)
- **PC-xT Surface**: Para cada frame de tracking, criar superfície que combina:
  - O "valor" da zona (xT) com "quem controla" (pitch control)
  - `PC_xT_atk(x,y,t) = xT(x,y) × PC_ataque(x,y,t)`
  - Interpretação: "ameaça controlada pelo ataque em cada ponto do campo"

- **Atribuição individual**:
  - Decompor o pitch control por jogador (já disponível no modelo)
  - `Responsabilidade_j(x,y,t) = PC_j(x,y,t) / Σ PC_defesa(x,y,t)`

#### Etapa 5 — Métrica Final
- **DEI (Defensive Effectiveness Index)**:
  ```
  DEI_j(jogo) = - Σ_t [ΔPC_xT_atk(t)] × Resp_j(t)
  ```
  - Negativo porque estamos medindo a **redução** de ameaça
  - Maior DEI = defensor mais efetivo em reduzir ameaça

#### Etapa 6 — Validação
1. **Correlação com valor de mercado** (como DAxT e DEFCON fizeram)
2. **Ranking comparativo** com métricas conhecidas (PPDA, tackles, interceptions)
3. **Análise por posição** (CB, FB, CDM)
4. **Estudo de caso** com jogadores conhecidos

---

## 6. Comparação da Proposta com a Literatura

| Aspecto | DAxT | DEFCON | CDHMM | **Sua Proposta** |
|---------|------|--------|-------|------------------|
| Dados usados | Evento | Evento + Tracking | Tracking | **Evento + Tracking** |
| Métrica ofensiva base | xT | EPV (custom) | Prob. recepção | **xT** |
| Contexto espacial | ❌ | ✅ (GAT) | ✅ (HMM) | **✅ (Pitch Control)** |
| Ações avaliadas | Tackles, Interc. | Todas | Off-ball (set pieces) | **Todas (on + off-ball)** |
| Atribuição individual | ✅ | ✅ | ✅ | **✅** |
| Complexidade | Baixa | Alta (GAT) | Alta (HMM+GNN) | **Média** |
| Interpretabilidade | Alta | Média | Alta | **Alta** |
| Escopo | Open play | Open play | Set pieces | **Open play** |
| Disponibilidade de dados | Evento (fácil) | Tracking (difícil) | Tracking (difícil) | **Misto** |

---

## 7. Diferencial e Contribuição Original

> [!IMPORTANT]
> **O seu diferencial central é:**
> Nenhum artigo na literatura cruza explicitamente **xT** (simples, interpretável, baseado em eventos) com **pitch control** (espacial, contínuo, baseado em tracking) para criar uma métrica de efetividade defensiva individual.

### Por que isso é valioso?

1. **xT é amplamente adotado** na indústria → sua métrica será imediatamente compreensível
2. **Pitch control já é implementável** → existem bibliotecas open-source
3. **A fusão é original** → preenche o gap entre abordagens event-only e tracking-only
4. **Escalável** → pode ser aplicada em qualquer liga com dados de tracking
5. **Mais simples que DEFCON** → não requer GNNs, mais acessível para times menores

---

## 8. Riscos e Mitigações

| Risco | Probabilidade | Impacto | Mitigação |
|-------|---------------|---------|-----------|
| Dados de tracking indisponíveis | Média | Alto | Usar Metrica Sports (gratuito) ou SkillCorner open data |
| Sincronização evento/tracking falha | Baixa | Médio | Usar dados pré-sincronizados |
| xT muito simples para capturar contexto | Média | Médio | Usar xT como baseline, considerar VAEP como extensão |
| Pitch control ignora dinâmica tática | Média | Médio | Usar modelo com velocidade (Spearman) |
| Validação difícil sem ground truth | Alta | Alto | Múltiplas validações (mercado, experts, correlações) |
| Atribuição individual controversa | Média | Médio | Documentar limitações, comparar com DEFCON |

---

## 9. Perguntas em Aberto para Você

> [!WARNING]
> Antes de prosseguir para a implementação, preciso esclarecer:

1. **Qual fonte de dados você tem acesso?**
   - StatsBomb open data? Wyscout? SkillCorner? Metrica Sports?
   - Tem dados de tracking reais ou usaremos dados públicos/sintéticos?

2. **Qual é o escopo do projeto?**
   - É um trabalho de disciplina (semestre)? TCC? Artigo? Competição?
   - Isso define o nível de ambição possível.

3. **Qual liga/competição quer focar?**
   - Isso determina a disponibilidade de dados.

4. **Há preferência por abordagem?**
   - Abordagem B (PC-xT) é a que eu mais recomendo para começar.
   - Quer explorar alguma das outras também?

5. **Existem requisitos de ferramentas/linguagem?**
   - Python com pandas/numpy/scipy é o padrão na área.
   - Bibliotecas: kloppy, mplsoccer, socceraction

6. **A biblioteca que você mencionou que faz o cruzamento evento/tracking — é o kloppy/databallpy ou outra?**

---

## 10. Próximos Passos Sugeridos

1. ✅ **Análise dos artigos** (este documento)
2. ⬜ Definir dados e escopo (após suas respostas)
3. ⬜ Implementar modelo xT baseline
4. ⬜ Implementar modelo pitch control
5. ⬜ Criar superfície PC-xT fusionada
6. ⬜ Definir e implementar métrica DEI
7. ⬜ Validação e análise de resultados
8. ⬜ Documentação e relatório final
