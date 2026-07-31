# Dicionário de Dados

## 1. Dataset bruto — `data/raw/Online_Retail.xlsx`

Fonte: [Online Retail Dataset](https://archive.ics.uci.edu/dataset/352/online+retail) (UCI Machine Learning Repository).
Transações de um varejista online do Reino Unido (presentes/utilidades domésticas), entre 01/12/2010 e 09/12/2011.

| Coluna | Tipo | Descrição |
|---|---|---|
| `InvoiceNo` | string | Número da nota fiscal/pedido. Prefixo `C` indica cancelamento. |
| `StockCode` | string | Código do produto (SKU). |
| `Description` | string | Nome/descrição do produto. |
| `Quantity` | int | Quantidade de itens no pedido. Negativa em devoluções/cancelamentos. |
| `InvoiceDate` | datetime | Data e hora do pedido. |
| `UnitPrice` | float | Preço unitário, em libras esterlinas (£). |
| `CustomerID` | float | Identificador do cliente. Ausente (`NaN`) em ~25% das linhas (compras sem cadastro). |
| `Country` | string | País de entrega. |

**541.909 linhas, 8 colunas.**

## 2. Transações limpas — `data/processed/transactions_clean.csv`

Saída de `src/data_prep.py`. Regras de limpeza aplicadas:

1. Remove linhas sem `CustomerID` (compras não identificáveis a um cliente).
2. Remove cancelamentos (`InvoiceNo` iniciado em `"C"`).
3. Remove `Quantity <= 0` e `UnitPrice <= 0`.
4. Remove códigos administrativos que não são produtos: `POST`, `DOT`, `M`, `C2`,
   `D`, `S`, `BANK CHARGES`, `PADS`, `CRUK`, `AMAZONFEE`, `B`.
5. Remove duplicatas exatas.
6. Adiciona `TotalPrice = Quantity * UnitPrice`.

**Resultado: 391.150 transações, 4.334 clientes únicos.**

## 3. Features RFM — `data/processed/rfm_features.csv`

Uma linha por `CustomerID`, agregada a partir das transações limpas (`src/rfm_features.py`).
Data de referência (`snapshot_date`) = último dia do dataset + 1 dia (10/12/2011).

| Coluna | Descrição | Cálculo |
|---|---|---|
| `Recency` | Dias desde a última compra | `snapshot_date - data_do_ultimo_pedido` |
| `Frequency` | Número de pedidos (invoices) distintos | `nunique(InvoiceNo)` por cliente |
| `Monetary` | Valor total gasto (£) | `soma(TotalPrice)` por cliente |
| `Avg_Ticket` | Ticket médio por pedido (£) | `Monetary / Frequency` |
| `Std_Interval` | Desvio-padrão, em dias, do intervalo entre pedidos consecutivos (regularidade de compra) | `std(diff(datas_dos_pedidos))`; clientes com 1 único pedido recebem `0` (não há intervalo a medir) |
| `Tenure_Days` | Dias desde a primeira compra | `snapshot_date - data_do_primeiro_pedido`. Não é uma feature RFM clássica e **não** é usada na clusterização — serve apenas para diferenciar, na interpretação de negócio, um cliente "Novo" (poucas compras porque é recente) de um cliente inativo há muito tempo. |

## 4. Base segmentada — `data/processed/rfm_segmented.csv`

`rfm_features.csv` + saída da clusterização (`src/clustering.py`) e do mapeamento de personas (`src/segment_profiles.py`):

| Coluna | Descrição |
|---|---|
| `Cluster_KMeans` | Cluster atribuído pelo K-Means (0 a K-1), no espaço PCA. |
| `Cluster_DBSCAN` | Cluster atribuído pelo DBSCAN (`-1` = ruído/outlier). |
| `PC1`, `PC2`, `PC3` | Coordenadas do cliente nos 3 componentes principais usados na clusterização (~94% da variância das 5 features RFM). |
| `Segmento` | Nome da persona de negócio (VIP, Dormentes, Novos, Grandes Compradores, Frequentes), atribuída por regras sobre as médias de cada cluster — ver `METODOLOGIA.md`. |

## 5. Pré-processamento aplicado antes da clusterização

Não fica salvo em CSV (é feito em memória por `clustering.preprocess_features`), mas é essencial para reproduzir os resultados:

1. **Winsorização**: `Frequency`, `Monetary`, `Avg_Ticket` e `Std_Interval` são limitadas ao percentil 99 (reduz a influência de poucos clientes com gasto extremo).
2. **Transformação log1p** nas mesmas 4 colunas (todas com assimetria > 2 antes da transformação).
3. **Padronização** (`StandardScaler`, média 0 / desvio 1) das 5 features RFM.
4. **PCA** para 3 componentes (retêm ~94% da variância) — é este espaço de 3 dimensões, não as 5 features originais, que alimenta o K-Means e o DBSCAN.
