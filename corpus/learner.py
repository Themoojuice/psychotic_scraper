"""Learns from the judge: predicts how Gemini would score an unjudged account.

The rule-based diamond_pre shortlist is a blunt instrument (in v7 about 1 in 11 judged candidates was a diamond).
Every judged account is a labelled example, so as judgments accumulate this model learns which wording,
length and cue patterns go with high scores, and its predictions decide what gets judged next and which
writers and threads the crawl follows. A share of picks stays random so it keeps learning beyond its own bias.

Uses scikit-learn (hashed word and word-pair features plus the cue counts, ridge regression) when available,
otherwise a ridge on the cue counts alone.
"""
from __future__ import annotations

import math

MIN_LABELS = 40


def fallback(d: dict) -> float:
    """Judge-scale guess (1-10) from the rule-based shortlist score, used until the model is trained."""
    q = 3.0 + 0.5 * float(d.get("diamond_pre", 0.0))
    if d.get("label") != "nugget":
        q -= 1.0
    return max(1.0, min(9.0, q))


def numeric(d: dict) -> list[float]:
    w = int(d.get("words", 0) or 0)
    return [
        float(d.get("n_hindsight", 0)), float(d.get("n_narrative", 0)), float(len(d.get("recovery", []) or [])),
        float(min(len(d.get("experience", []) or []), 10)), float(len(d.get("onset", []) or [])),
        float(len(d.get("insight", []) or [])), float(len(d.get("active", []) or [])), float(bool(d.get("carer"))),
        math.log1p(w), float(d.get("core", 0.0)), float(d.get("diamond_pre", 0.0)),
        float(d.get("kind") == "post"), float(w < 200), float(w > 1500),
    ]


def rank_corr(a, b) -> float | None:
    """Spearman rank correlation (no scipy needed)."""
    import numpy as np
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 5 or a.std() == 0 or b.std() == 0:
        return None
    ra, rb = a.argsort().argsort().astype(float), b.argsort().argsort().astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


class QualityModel:
    def __init__(self, log=print):
        self.log = log
        self.trained = False
        self.n = 0
        self.cv_corr: float | None = None
        self.heur_corr: float | None = None
        self.kind = ""
        self._model = None
        self._hv = None
        self._mu = self._sd = None
        try:
            from sklearn.feature_extraction.text import HashingVectorizer  # noqa: F401
            from sklearn.linear_model import Ridge  # noqa: F401
            self._sk = True
        except Exception:  # noqa: BLE001
            self._sk = False

    # ------------------------------------------------------------ features
    def _X(self, ds: list[dict]):
        import numpy as np
        num = (np.asarray([numeric(d) for d in ds], float) - self._mu) / self._sd
        if not self._sk:
            return np.hstack([num, np.ones((len(ds), 1))])
        from scipy.sparse import csr_matrix, hstack
        txt = self._hv.transform([(d.get("text") or "")[:8000] for d in ds])
        return hstack([txt, csr_matrix(num * 0.35)]).tocsr()

    def _fit_on(self, ds, y):
        import numpy as np
        X = self._X(ds)
        if self._sk:
            from sklearn.linear_model import Ridge
            m = Ridge(alpha=1.5)
            m.fit(X, y)
            return m
        lam = 3.0 * np.eye(X.shape[1])
        lam[-1, -1] = 0.0
        return np.linalg.solve(X.T @ X + lam, X.T @ y)

    def _pred(self, m, ds):
        X = self._X(ds)
        return m.predict(X) if self._sk else X @ m

    # ------------------------------------------------------------ public
    def fit(self, ds: list[dict], scores: list[float]) -> bool:
        import numpy as np
        if len(ds) < MIN_LABELS:
            return False
        y = np.asarray(scores, float)
        num = np.asarray([numeric(d) for d in ds], float)
        self._mu, self._sd = num.mean(0), num.std(0) + 1e-6
        if self._sk:
            from sklearn.feature_extraction.text import HashingVectorizer
            self._hv = HashingVectorizer(n_features=2 ** 18, ngram_range=(1, 2), alternate_sign=False,
                                         binary=True, norm="l2")
        # out-of-fold estimate of how well it ranks accounts (vs the rule-based shortlist)
        k = 4 if len(ds) >= 80 else 3
        fold = np.random.default_rng(0).permutation(len(ds)) % k
        oof = np.zeros(len(ds))
        idx = np.arange(len(ds))
        for f in range(k):
            te, tr = idx[fold == f], idx[fold != f]
            m = self._fit_on([ds[i] for i in tr], y[tr])
            oof[te] = self._pred(m, [ds[i] for i in te])
        self.cv_corr = rank_corr(oof, y)
        self.heur_corr = rank_corr([d.get("diamond_pre", 0.0) for d in ds], y)
        self._model = self._fit_on(ds, y)
        self.trained, self.n = True, len(ds)
        self.kind = "words + cues" if self._sk else "cues only"
        return True

    def predict(self, ds: list[dict]) -> list[float]:
        if not ds:
            return []
        if not self.trained:
            return [fallback(d) for d in ds]
        import numpy as np
        p = np.clip(self._pred(self._model, ds), 1.0, 10.0)
        return [float(v) for v in p]

    def summary(self) -> str:
        if not self.trained:
            return "learner: not trained yet (using the rule-based shortlist)"
        c = "?" if self.cv_corr is None else f"{self.cv_corr:.2f}"
        h = "?" if self.heur_corr is None else f"{self.heur_corr:.2f}"
        return f"learner ({self.kind}): trained on {self.n:,} judged posts; ranks them at {c} vs {h} for the rule-based score"
