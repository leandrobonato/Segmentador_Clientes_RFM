# Cluster Card — Segmentador de Clientes RFM

Documentação do modelo de clusterização, no espírito de um *model card*,
adaptada para um modelo não supervisionado.

## Visão geral

| | |
|---|---|
| **Tipo de modelo** | Clusterização não supervisionada |
| **Algoritmo principal** | K-Means (`scikit-learn`), K=5 |
| **Algoritmo de comparação** | DBSCAN (`scikit-learn`), usado como detector de outliers |
| **Entrada** | 5 features RFM por cliente (Recency, Frequency, Monetary, Avg_Ticket, Std_Interval) |
| **Saída** | Rótulo de cluster (0–4) + persona de negócio (VIP, Dormentes, Novos, Grandes Compradores, Frequentes) |
| **Dados de treino** | 4.334 clientes, Online Retail Dataset (UCI), transações 12/2010–12/2011 |
| **Artefatos salvos** | `models/kmeans_model.joblib`, `models/scaler.joblib`, `models/pca_model.joblib` |

## Pipeline de inferência (para novos clientes)

1. Calcular as 5 features RFM do cliente a partir do histórico de transações
   (mesma lógica de `src/rfm_features.build_rfm`).
2. Aplicar o mesmo cap de outliers (percentil 99 **do conjunto de treino
   original** — não recalcular por cliente novo) + `log1p` nas 4 features
   assimétricas.
3. Transformar com o `scaler.joblib` (`StandardScaler` já ajustado).
4. Projetar com o `pca_model.joblib` (3 componentes).
5. Prever o cluster com `kmeans_model.joblib.predict(...)`.
6. Mapear o índice do cluster para a persona (a atribuição de nomes é
   determinística para o treino atual, mas caso o modelo seja re-treinado, a
   ordem dos clusters pode mudar — sempre re-executar
   `segment_profiles.assign_personas` após retreinar, nunca fixar o índice
   numérico do cluster como a persona).

## Métricas de avaliação

| Métrica | Valor |
|---|---|
| Silhouette Score (K-Means, K=5) | **0,353** |
| Inércia (K=5) | 5.053,6 |
| Variância explicada pelo PCA (3 componentes) | 94,0% |
| Clusters DBSCAN | 6 (+ 273 pontos de ruído, 6,3% da base) |
| eps do DBSCAN | 0,341 |
| min_samples do DBSCAN | 6 |

Ver `docs/METODOLOGIA.md` §5 para a tabela completa de silhouette/inércia por
K e a justificativa da escolha de K=5 sobre o K=2 estatisticamente "ótimo".

## Casos de uso pretendidos

- Segmentar a base de clientes para campanhas de marketing diferenciadas por
  persona (conteúdo, canal, oferta).
- Priorizar orçamento de retenção (Dormentes) e upsell (VIP/Grandes
  Compradores).
- Identificar, via DBSCAN, clientes com padrão de compra atípico para
  investigação manual (ex. possível fraude, compra corporativa/atacado fora
  do padrão de varejo).

## Fora do escopo / não recomendado

- **Não é um modelo preditivo**: não prevê se um cliente específico vai
  comprar, cancelar ou virar VIP — apenas agrupa comportamento passado.
- **Não deve ser usado para decisões individuais sensíveis** (crédito, preço
  personalizado por cliente) sem validação adicional — é uma ferramenta de
  segmentação agregada para marketing.
- Os limiares numéricos de cada persona são específicos deste dataset/período
  e devem ser recalibrados para outro negócio, categoria de produto ou país
  predominante.

## Retreinamento

Recomenda-se reprocessar a segmentação periodicamente (sugestão: mensal),
executando `python main.py` com uma extração atualizada de transações — o
comportamento de compra muda ao longo do tempo (sazonalidade, clientes que
migram de segmento). Ao retreinar:

- O `StandardScaler` e o `PCA` devem ser reajustados nos dados novos (não
  reutilizar os artefatos antigos "congelados" indefinidamente).
- Conferir se K=5 continua sendo a melhor escolha (rodar novamente o cotovelo
  + silhouette) — o número ideal de segmentos pode mudar com o crescimento da
  base.
