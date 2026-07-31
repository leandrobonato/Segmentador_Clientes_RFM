"""Caminhos e constantes usados em todo o pipeline."""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = ROOT_DIR / "data" / "raw" / "Online_Retail.xlsx"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
TRANSACTIONS_CLEAN_PATH = PROCESSED_DIR / "transactions_clean.csv"
RFM_PATH = PROCESSED_DIR / "rfm_features.csv"
RFM_SEGMENTED_PATH = PROCESSED_DIR / "rfm_segmented.csv"

MODELS_DIR = ROOT_DIR / "models"
KMEANS_MODEL_PATH = MODELS_DIR / "kmeans_model.joblib"
SCALER_PATH = MODELS_DIR / "scaler.joblib"

FIGURES_DIR = ROOT_DIR / "reports" / "figures"
REPORTS_DIR = ROOT_DIR / "reports"

RANDOM_STATE = 42

# Faixa de K avaliada para o método do cotovelo / silhouette
K_RANGE = range(2, 11)

RFM_FEATURE_COLUMNS = ["Recency", "Frequency", "Monetary", "Avg_Ticket", "Std_Interval"]

# Percentil usado para limitar (winsorizar) outliers extremos de gasto antes
# da transformação log — evita que poucos clientes com Monetary/Avg_Ticket
# muito acima da mediana dominem a distância euclidiana do K-Means.
OUTLIER_CAP_PERCENTILE = 0.99

# Nº de componentes principais usado como espaço de clusterização (reduz
# ruído/correlação entre as 5 features RFM; retém ~94% da variância).
PCA_COMPONENTS_CLUSTERING = 3

# K final escolhido: 5 clusters, alinhado aos 5 perfis de negócio (VIP,
# Dormentes, Novos, Grandes Compradores, Frequentes). K=4 tem silhouette
# ligeiramente maior (~0.39 vs ~0.35), mas funde "Grandes Compradores" e
# "Dormentes de alto valor" em um único grupo, perdendo a distinção que o
# time de marketing precisa para campanhas diferentes.
FINAL_K = 5
