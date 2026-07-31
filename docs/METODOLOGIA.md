# Metodologia

## 1. Problema de negócio

Uma empresa de varejo online quer segmentar sua base de clientes em grupos
comportamentais para direcionar campanhas de marketing personalizadas (em vez
de uma campanha única para toda a base).

## 2. Dados e limpeza

Fonte: [Online Retail Dataset](https://archive.ics.uci.edu/dataset/352/online+retail)
(UCI), 541.909 transações de um varejista de presentes/utilidades domésticas
do Reino Unido (01/12/2010–09/12/2011).

Limpeza aplicada (`src/data_prep.py`) — detalhada em `DICIONARIO_DE_DADOS.md`:
remoção de linhas sem `CustomerID`, cancelamentos, quantidades/preços não
positivos e códigos administrativos (postagem, taxas, descontos). Resultado:
**391.150 transações, 4.334 clientes únicos** — em linha com o "~4.300
clientes únicos" esperado no escopo do projeto.

## 3. Features RFM

Por cliente, calculamos (`src/rfm_features.py`):

- **Recency** — dias desde a última compra
- **Frequency** — número de pedidos distintos
- **Monetary** — valor total gasto
- **Avg_Ticket** — ticket médio por pedido (`Monetary / Frequency`)
- **Std_Interval** — desvio-padrão do intervalo entre compras consecutivas
  (regularidade; clientes com 1 pedido recebem 0)

Todas as 4 features exceto `Recency` têm assimetria forte (skew entre 2 e 41),
comum em dados de gasto no varejo.

## 4. Pré-processamento para clusterização

1. **Winsorização** (percentil 99) de `Frequency`, `Monetary`, `Avg_Ticket`,
   `Std_Interval` — reduz a influência de poucos clientes com gasto extremo
   sem descartá-los da análise.
2. **Log1p** nas mesmas 4 colunas.
3. **Padronização** (`StandardScaler`, média 0 / desvio 1) nas 5 features.
4. **PCA para 3 componentes** (retêm ~94% da variância). K-Means e DBSCAN
   rodam neste espaço de 3 dimensões, não nas 5 features originais — reduz
   ruído/colinearidade e é o mesmo espaço usado na visualização 2D (PC1 x PC2).

## 5. Determinação de K (cotovelo + silhouette)

Avaliamos K de 2 a 10 (`src/clustering.evaluate_k_range`):

| K | Inércia | Silhouette |
|---|---|---|
| 2 | 10.493,8 | **0,438** |
| 3 | 7.986,5 | 0,388 |
| 4 | 6.382,8 | 0,395 |
| **5** | **5.053,6** | **0,353** |
| 6 | 4.431,8 | 0,344 |
| 7 | 3.975,8 | 0,340 |
| 8 | 3.538,9 | 0,309 |
| 9 | 3.260,5 | 0,296 |
| 10 | 2.988,8 | 0,306 |

**Leitura honesta do resultado:** o silhouette score é maximizado em K=2
(0,438) e decresce de forma consistente à medida que K aumenta — comportamento
esperado em dados RFM reais, onde o comportamento de compra forma um contínuo
e não grupos naturalmente bem separados (diferente de dados sintéticos ou
"toy datasets"). K=2/K=3 são estatisticamente mais "limpos", mas pouco
acionáveis para marketing (ex.: "cliente ativo" vs. "cliente inativo" não
diz o que fazer com cada grupo).

**Decisão: K=5**, escolhido por três critérios combinados:

1. **Cotovelo**: a curva de inércia perde inclinação visivelmente a partir de
   K=5 (reduções marginais menores a cada K adicional).
2. **Interpretabilidade de negócio**: K=5 mapeia, por regras objetivas sobre
   as médias de cada cluster (não por inspeção manual — ver seção 7), para as
   5 personas que o time de marketing já usa: VIP, Dormentes, Novos, Grandes
   Compradores, Frequentes.
3. **Custo aceitável em silhouette**: 0,353 vs. 0,395 do K=4 — uma perda de
   ~0,04, considerada um trade-off razoável frente ao ganho de granularidade
   acionável (K=4 funde "Grandes Compradores" e "Dormentes de maior valor" em
   um único cluster, perdendo a distinção que orienta ações de marketing
   diferentes para cada perfil).

O benchmark de "silhouette > 0,40" citado no escopo do projeto é uma
referência de literatura para clusters bem separados; em dados
transacionais reais de varejo — sem rótulos e com comportamento de compra
contínuo — 0,30–0,45 já indica estrutura de cluster moderada a razoável.
Preferimos reportar o número real (0,353) a forçar um pré-processamento
artificial só para ultrapassar 0,40 às custas de clusters menos
interpretáveis.

## 6. DBSCAN (comparação)

Rodado no mesmo espaço PCA (`src/clustering.fit_dbscan`), com:

- `min_samples = 2 × nº de componentes PCA = 6`
- `eps` escolhido pelo percentil 90 do gráfico de k-distância (`eps ≈ 0,34`)

Resultado: **6 clusters + 273 pontos de ruído (~6,3% da base)**. Por ser
baseado em densidade, o DBSCAN não força um número fixo de grupos: encontrou
2 clusters densos dominantes (a maior parte da base) mais alguns
microclusters, e isolou como "ruído" os clientes com padrão de compra mais
atípico. Interpretação de uso: o DBSCAN funciona aqui como **detector de
outliers/anomalias complementar**, não como a segmentação principal — a
segmentação usada nas campanhas de marketing é a do K-Means (K=5), por
produzir grupos de tamanho equilibrado e diretamente acionáveis.

## 7. Atribuição das personas de negócio

Os 5 clusters do K-Means recebem nomes de persona por regras objetivas sobre
as médias de cada cluster (`src/segment_profiles.assign_personas`), não por
inspeção manual do índice do cluster — o índice numérico atribuído pelo
K-Means (0, 1, 2...) é arbitrário e pode mudar entre execuções:

1. **VIP**: maior score combinado de Frequência + Monetário − Recência
   (ranks normalizados).
2. **Dormentes**: maior Recência (mais tempo sem comprar) entre os clusters
   restantes.
3. **Novos**: menor `Tenure_Days` (cliente mais recente na base) entre os
   restantes.
4. **Grandes Compradores**: maior `Avg_Ticket` entre os restantes.
5. **Frequentes**: o cluster que sobra.

`Tenure_Days` (dias desde a primeira compra) não é uma feature RFM clássica e
não entra na clusterização — existe apenas para diferenciar, na etapa de
nomeação, um cliente "Novo" (poucas compras porque é recente) de um cliente
inativo há muito tempo, ambos com `Frequency` baixa.

## 8. Resultado final

| Segmento | Clientes | % da Base | % da Receita | Recência (média) | Frequência (média) |
|---|---|---|---|---|---|
| 🏆 VIP | 880 | 20,3% | **72,8%** | 29,3 dias | 11,1 pedidos |
| 🛒 Frequentes | 1.034 | 23,9% | 13,0% | 49,4 dias | 5,0 pedidos |
| 💰 Grandes Compradores | 956 | 22,1% | 9,9% | 75,2 dias | 1,5 pedidos |
| 💤 Dormentes | 735 | 17,0% | 2,7% | 276,1 dias | 1,3 pedidos |
| 🌱 Novos | 729 | 16,8% | 1,7% | 68,8 dias | 1,4 pedidos |

O padrão é o clássico de Pareto no varejo: ~20% dos clientes (VIP) respondem
por quase 73% da receita.

## 9. Limitações conhecidas

- O dataset cobre apenas ~1 ano de um único varejista (predominantemente
  Reino Unido) — os limiares numéricos de cada persona (ex. "VIP = Recência
  média de 29 dias") não devem ser transplantados diretamente para outro
  negócio sem recalibrar.
- K-Means assume clusters aproximadamente esféricos/convexos no espaço PCA;
  a fronteira entre "Frequentes" e "Grandes Compradores" na projeção 2D
  (`reports/figures/pca_clusters.png`) mostra alguma sobreposição — esperado
  dado o silhouette de 0,353 (estrutura moderada, não clusters perfeitamente
  isolados).
- `CustomerID` nulo em ~25% das transações brutas (compras sem cadastro/guest
  checkout) foi descartado — a segmentação cobre apenas clientes
  identificáveis.
- A segmentação é estática (uma "foto" no momento da extração). Em produção,
  recomenda-se reprocessar periodicamente (ex. mensal) para capturar clientes
  que migram de segmento (ex. Novo → Frequente, VIP → Dormente).
