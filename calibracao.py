"""Calibração da probabilidade e faixas de confiança (usado pelo train.py e pelo app).

O `Calibrador` vai dentro de `models/modelo_alerta.joblib`. Ele precisa morar num módulo
importável (e não no train.py): o train.py roda como script, e uma classe definida ali
seria salva como `__main__.Calibrador`, que o app não consegue abrir.
"""

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from config import FAIXAS_CONFIANCA, METODO_CALIBRACAO


class Calibrador:
    """Transforma um escore (probabilidade do modelo ou MW da regra) em probabilidade."""

    def __init__(self, metodo: str = METODO_CALIBRACAO):
        self.metodo = metodo

    def fit(self, escore: np.ndarray, y: np.ndarray) -> "Calibrador":
        escore, y = np.asarray(escore, dtype=float), np.asarray(y, dtype=int)
        if self.metodo == "isotonica":
            self._modelo = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            self._modelo.fit(escore, y)
        elif self.metodo == "sigmoide":
            self._centro, self._escala = float(np.mean(escore)), float(np.std(escore) or 1.0)
            self._modelo = LogisticRegression(C=1e6, max_iter=1000)
            self._modelo.fit(((escore - self._centro) / self._escala).reshape(-1, 1), y)
        else:
            msg = f"METODO_CALIBRACAO desconhecido: {self.metodo}"
            raise ValueError(msg)
        return self

    def predict(self, escore: np.ndarray) -> np.ndarray:
        escore = np.asarray(escore, dtype=float)
        if self.metodo == "isotonica":
            return self._modelo.predict(escore)
        x = ((escore - self._centro) / self._escala).reshape(-1, 1)
        return self._modelo.predict_proba(x)[:, 1]


class RegraProximidade:
    """Modelo de uma variável: o escore é a média de 24h da geração (MW).

    Vira probabilidade pelo `Calibrador`, ajustado aos dados como nos outros modelos. Mora
    aqui (e não no train.py) pelo mesmo motivo do Calibrador: o joblib precisa abri-la.
    """

    def __init__(self, coluna: str):
        self.coluna = coluna

    def escore(self, X) -> np.ndarray:
        return np.asarray(X[self.coluna], dtype=float)


def escore_modelo(modelo, X) -> np.ndarray:
    """Escore de qualquer modelo do produto (regra ou modelo do scikit-learn)."""
    if hasattr(modelo, "escore"):
        return modelo.escore(X)
    return modelo.predict_proba(X)[:, 1]


def faixa_de(prob: np.ndarray, faixas=FAIXAS_CONFIANCA) -> np.ndarray:
    """Nome da faixa (baixa/media/alta) de cada probabilidade calibrada."""
    nomes = np.array([nome for nome, _ in faixas])
    cortes = np.array([corte for _, corte in faixas][1:])
    return nomes[np.searchsorted(cortes, np.asarray(prob), side="right")]
