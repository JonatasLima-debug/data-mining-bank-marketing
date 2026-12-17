"""Carga e preparação dos dados, compartilhadas entre os notebooks."""
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAIZ = Path(__file__).resolve().parents[1]
CAMINHO_DADOS = RAIZ / "data" / "bank_marketing.csv"
CAMINHO_MODELO = RAIZ / "models" / "mlp_original.joblib"
COLUNAS_COM_AUSENTES = ["job", "education", "contact", "poutcome"]
SEMENTE = 42


def carregar_dados():
    """Retorna (X, y). Baixa da UCI na primeira execução e guarda uma cópia em data/."""
    if CAMINHO_DADOS.exists():
        dados = pd.read_csv(CAMINHO_DADOS)
    else:
        from ucimlrepo import fetch_ucirepo

        base = fetch_ucirepo(id=222)
        dados = pd.concat([base.data.features, base.data.targets], axis=1)
        CAMINHO_DADOS.parent.mkdir(exist_ok=True)
        dados.to_csv(CAMINHO_DADOS, index=False)
    return dados.drop(columns="y"), dados["y"]


def limpar_dados(X, y):
    """Preenche ausentes com 'unknown' e remove o outlier previous == 275."""
    X = X.copy()
    X[COLUNAS_COM_AUSENTES] = X[COLUNAS_COM_AUSENTES].fillna("unknown")
    manter = X["previous"] != 275
    return X[manter], y[manter]


def preparar_dados():
    """Limpa, divide (80/20 estratificado) e transforma os dados.

    O pré-processador é ajustado somente no conjunto de treino.
    """
    X, y = limpar_dados(*carregar_dados())
    y = (y == "yes").astype(int).to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEMENTE, stratify=y
    )
    numericas = X_train.select_dtypes(include="number").columns
    categoricas = X_train.select_dtypes(exclude="number").columns
    preprocessador = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), categoricas),
            ("num", StandardScaler(), numericas),
        ]
    )
    return (
        preprocessador.fit_transform(X_train),
        preprocessador.transform(X_test),
        y_train,
        y_test,
    )
