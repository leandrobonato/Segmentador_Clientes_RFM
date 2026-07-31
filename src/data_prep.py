"""Carregamento e limpeza do dataset Online Retail (UCI)."""
import pandas as pd

from src.config import RAW_DATA_PATH, TRANSACTIONS_CLEAN_PATH

# Códigos administrativos (postagem, taxas, descontos, amostras) que não
# representam produtos comprados e distorceriam Frequência/Monetário.
ADMIN_STOCK_CODES = {
    "POST", "D", "C2", "M", "m", "BANK CHARGES", "PADS",
    "DOT", "CRUK", "AMAZONFEE", "S", "B",
}


def load_raw_transactions(path=RAW_DATA_PATH) -> pd.DataFrame:
    return pd.read_excel(path)


def clean_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica as regras de limpeza do dataset transacional.

    Remove: linhas sem CustomerID, cancelamentos (InvoiceNo iniciado em 'C'),
    quantidades/preços não positivos e códigos administrativos (postagem,
    taxas, descontos) que não são produtos.
    """
    df = df.copy()

    df = df.dropna(subset=["CustomerID"])
    df["CustomerID"] = df["CustomerID"].astype(int)

    df["InvoiceNo"] = df["InvoiceNo"].astype(str)
    df = df[~df["InvoiceNo"].str.startswith("C")]

    df = df[df["Quantity"] > 0]
    df = df[df["UnitPrice"] > 0]

    df["StockCode"] = df["StockCode"].astype(str)
    df = df[~df["StockCode"].isin(ADMIN_STOCK_CODES)]

    df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]

    df = df.drop_duplicates()

    return df.reset_index(drop=True)


def run(save: bool = True) -> pd.DataFrame:
    raw = load_raw_transactions()
    clean = clean_transactions(raw)
    if save:
        TRANSACTIONS_CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
        clean.to_csv(TRANSACTIONS_CLEAN_PATH, index=False)
    return clean


if __name__ == "__main__":
    clean = run()
    print(f"Transações após limpeza: {len(clean):,}")
    print(f"Clientes únicos: {clean['CustomerID'].nunique():,}")
    print(f"Faturamento total: £{clean['TotalPrice'].sum():,.2f}")
