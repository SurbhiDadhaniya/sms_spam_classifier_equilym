"""
Shared feature-engineering helpers imported by train.py, predict.py and app.py.
Keeping them in one module ensures joblib can unpickle the pipeline from any script.
"""

import re
import numpy as np
import scipy.sparse as sp
from sklearn.base import BaseEstimator, TransformerMixin

_URL_RE   = re.compile(r'https?://\S+|www\.\S+', re.I)
_PHONE_RE = re.compile(r'\b\d{7,}\b')
_MONEY_RE = re.compile(r'[£$€]\s*\d+')


def clean_text(text: str) -> str:
    text = _URL_RE.sub(' urltoken ', text)
    text = _PHONE_RE.sub(' phonetoken ', text)
    text = _MONEY_RE.sub(' moneytoken ', text)
    return re.sub(r'\s+', ' ', text).strip()


def clean_series(X):
    return [clean_text(t) for t in X]


class NumericFeatureExtractor(BaseEstimator, TransformerMixin):
    """10 hand-crafted numeric signals that complement bag-of-words features."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = []
        for t in X:
            t = t if isinstance(t, str) else ""
            n = max(len(t), 1)
            rows.append([
                len(t),
                len(t.split()),
                sum(1 for c in t if c.isupper()) / n,
                sum(1 for c in t if c.isdigit()) / n,
                t.count('!'),
                t.count('£') + t.count('$') + t.count('€'),
                int(bool(_URL_RE.search(t))),
                int(bool(_PHONE_RE.search(t))),
                t.count('?'),
                len(re.findall(r'[A-Z]{2,}', t)),
            ])
        return sp.csr_matrix(np.array(rows, dtype=np.float64))
