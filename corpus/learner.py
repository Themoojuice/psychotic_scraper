"""Learns from the judge: predicts how Gemini would score an unjudged account.

Every judged account is a labelled example. The model's predictions decide what gets judged next and which writers
and threads the crawl follows; a share of picks stays random so it keeps learning beyond its own bias.

v9.6 model (scikit-learn), chosen by repeated cross-validation on 628 real judged posts (see docs/learner.md):
  - text:  ridge regression on word and word-pair TF-IDF, 100 latent-topic dimensions (LSA, learnt from the
           unjudged candidates as well as the judged ones), the cue counts and simple style measures
  - parts: the same features predicting Gemini's four sub-scores (onset, insight, phenomenology, articulacy),
           summed; it is better at the very top, where diamonds are
  - cues:  gradient-boosted trees on the cue counts and style measures alone, which catch non-linear patterns
The three are blended (45 / 20 / 35 on a common scale) and mapped back onto Gemini's 1-10 scale with a line fitted
to the out-of-fold predictions. Each part is optional: anything that fails or lacks data drops out.
Without scikit-learn it falls back to a ridge on the cue counts.

v12 adds two parts once there are enough grades (tested by 5-fold cross-validation on 7,873 Claude Haiku v11
grades: agreement with Haiku rose from 0.75 to 0.77, and the model's top fifth went from holding 92% to 95% of
Haiku's diamonds):
  - chars: ridge regression on character 3-5-grams (spelling, slang and word fragments the word model misses)
  - sev:   the word features predicting the judge's severity rating (0-3), which also feeds the blend
and, from 200 grades, the blend weights are learnt from the out-of-fold predictions (non-negative least squares)
instead of fixed. predict_severity() gives the predicted severity on its own.
"""
from __future__ import annotations

import math
import re

MIN_LABELS = 40
TEXT_CHARS = 8000
MAX_UNLABELLED = 4000
WEIGHTS = {"text": 0.45, "parts": 0.20, "cues": 0.35, "chars": 0.20, "sev": 0.15}
CHAR_MIN = 300          # grades needed before the character n-gram part is added
SEV_MIN = 100           # severity ratings needed before the severity part is added
LEARN_WEIGHTS_MIN = 200  # grades needed before the blend weights are learnt rather than fixed
PART_NAMES = {"text": "words", "parts": "sub-scores", "cues": "cue trees", "chars": "character n-grams",
              "sev": "severity"}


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
        float(d.get("n_severe", 0)), float(d.get("n_relayed", 0)), float(d.get("n_mild", 0)),   # v11
    ]


_FIRST = re.compile(r"\b(?:i|me|my|myself|mine)\b", re.I)
_PAST = re.compile(r"\b\w+ed\b", re.I)
_TEMP = re.compile(r"\b(?:before|after|then|first|started|began|gradually|slowly|eventually|months?|weeks?|years?|"
                   r"days?|at first|at the time|looking back|in hindsight|now i)\b", re.I)
_SENSE = re.compile(r"\b(?:felt|feel|feeling|heard|hear|saw|see|seemed|noticed|thought|believed|convinced|realis|"
                    r"realiz)\w*", re.I)
_HEDGE = re.compile(r"\b(?:maybe|perhaps|i think|kind of|sort of|like)\b", re.I)
_QUOTE = re.compile(r"[\"“”]")
_SENT = re.compile(r"[.!?]+")
_TOK = re.compile(r"[a-z']+")


def style(d: dict) -> list[float]:
    """How it is written: first person, past tense, time words, perception words, hedges, sentence length..."""
    t = (d.get("text") or "")[:20000]
    w = max(1, len(t.split()))
    sents = max(1, len(_SENT.findall(t)))
    toks = _TOK.findall(t.lower()[:6000])[:400]
    return [len(_FIRST.findall(t)) / w, len(_PAST.findall(t)) / w, len(_TEMP.findall(t)) / w,
            len(_SENSE.findall(t)) / w, len(_HEDGE.findall(t)) / w, t.count("?") / sents, w / sents,
            math.log1p(t.count("\n\n") + 1), len(set(toks)) / max(1, len(toks)), len(_QUOTE.findall(t)) / w,
            sum(1 for c in t[:6000] if c.isupper()) / max(1, min(len(t), 6000))]


def rank_corr(a, b) -> float | None:
    """Spearman rank correlation (no scipy needed)."""
    import numpy as np
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 5 or a.std() == 0 or b.std() == 0:
        return None
    ra, rb = a.argsort().argsort().astype(float), b.argsort().argsort().astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def top_recall(pred, y, at: float = 9.0, frac: float = 0.2) -> float | None:
    """Share of the accounts Gemini scored `at`+ that land in the model's top `frac`."""
    import numpy as np
    pred, y = np.asarray(pred, float), np.asarray(y, float)
    pos = y >= at
    if pos.sum() < 3:
        return None
    k = max(1, int(round(frac * len(y))))
    return float(pos[np.argsort(-pred)[:k]].sum() / pos.sum())


class QualityModel:
    def __init__(self, log=print):
        self.log = log
        self.trained = False
        self.n = 0
        self.n_target = 0
        self.cv_corr: float | None = None
        self.heur_corr: float | None = None
        self.top20: float | None = None
        self.kind = ""
        self.parts: list[str] = []
        self._fitted: dict = {}
        self._z: dict = {}
        self._w: dict = dict(WEIGHTS)
        self._cv = None
        self.sev_corr: float | None = None
        self._cal = (5.0, 1.0)
        self._model = None
        self._eq = None
        self._mu = self._sd = None
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: F401
            from sklearn.linear_model import Ridge  # noqa: F401
            self._sk = True
        except Exception:  # noqa: BLE001
            self._sk = False

    # ------------------------------------------------------------ features
    def _dense(self, ds):
        import numpy as np
        D = np.asarray([numeric(d) + (style(d) if self._sk else []) for d in ds], float)
        return (D - self._mu) / self._sd

    def _fit_vectorisers(self, texts: list[str]) -> None:
        import numpy as np
        from sklearn.feature_extraction.text import TfidfVectorizer
        self._wv = None
        for min_df in (2, 1):
            try:
                self._wv = TfidfVectorizer(ngram_range=(1, 2), min_df=min_df, max_df=0.9, sublinear_tf=True,
                                           strip_accents="unicode", max_features=300_000, dtype=np.float32).fit(texts)
                break
            except ValueError:          # too few documents or words for this setting
                continue
        self._cv = None
        if self.n_target >= CHAR_MIN:
            try:
                self._cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=150_000,
                                           sublinear_tf=True, dtype=np.float32).fit([t[:4000] for t in texts])
            except Exception:  # noqa: BLE001 — an extra, not a requirement
                self._cv = None
        self._lb = self._svd = None
        if len(texts) >= 60:
            try:
                from sklearn.decomposition import TruncatedSVD
                lb = TfidfVectorizer(min_df=2, max_df=0.8, sublinear_tf=True, stop_words="english",
                                     dtype=np.float32).fit(texts)
                Xl = lb.transform(texts)
                k = min(100, Xl.shape[1] - 1, len(texts) - 1)
                if k >= 10:
                    self._lb, self._svd = lb, TruncatedSVD(k, random_state=0).fit(Xl)
            except Exception:  # noqa: BLE001 — latent topics are an extra, not a requirement
                self._lb = self._svd = None

    def _sparse(self, ds, D):
        import numpy as np
        from scipy.sparse import csr_matrix, hstack
        txt = [(d.get("text") or "")[:TEXT_CHARS] for d in ds]
        parts = [] if self._wv is None else [self._wv.transform(txt)]
        if self._svd is not None:
            Z = self._svd.transform(self._lb.transform(txt))
            parts.append(csr_matrix(Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)))
        parts.append(csr_matrix(D * 0.35))
        return hstack(parts).tocsr()

    def _chars(self, ds):
        if self._cv is None:
            return None
        return self._cv.transform([(d.get("text") or "")[:4000] for d in ds])

    # ------------------------------------------------------------ the three parts
    def _fit_parts(self, X, D, y, S, C=None, V=None):
        import numpy as np
        from sklearn.linear_model import Ridge
        out = {"text": Ridge(alpha=0.5).fit(X, y)}
        if S is not None:
            out["parts"] = Ridge(alpha=0.5).fit(X, S)
        if C is not None:
            out["chars"] = Ridge(alpha=2.0).fit(C, y)
        if V is not None:
            m = ~np.isnan(V)
            if m.sum() >= SEV_MIN:
                out["sev"] = Ridge(alpha=1.0).fit(X[np.where(m)[0]], V[m])
        if len(y) >= 80:
            try:
                from sklearn.ensemble import HistGradientBoostingRegressor
                out["cues"] = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=300,
                                                            l2_regularization=1.0, random_state=0).fit(D, y)
            except Exception:  # noqa: BLE001
                pass
        return out

    @staticmethod
    def _part_preds(models, X, D, C=None) -> dict:
        out = {}
        for name, m in models.items():
            if name == "chars" and C is None:
                continue
            p = m.predict(D if name == "cues" else C if name == "chars" else X)
            out[name] = p.sum(1) if name == "parts" else p
        return out

    def _blend(self, preds: dict):
        import numpy as np
        names = [n for n in self.parts if n in preds and self._w.get(n, 0) > 0]
        tot = sum(self._w[n] for n in names) or 1.0
        z = sum(self._w[n] / tot * (np.asarray(preds[n], float) - self._z[n][0]) / self._z[n][1] for n in names)
        a, b = self._cal
        return a + b * z

    def _learn_weights(self, oof: dict, y) -> None:
        """Blend weights from the out-of-fold predictions: non-negative least squares on the standardised parts."""
        import numpy as np
        self._w = {n: WEIGHTS[n] for n in self.parts}
        if len(y) < LEARN_WEIGHTS_MIN or len(self.parts) < 2:
            return
        try:
            from scipy.optimize import nnls
            Z = np.column_stack([(oof[n] - self._z[n][0]) / self._z[n][1] for n in self.parts])
            c, _ = nnls(Z, np.asarray(y, float) - float(np.mean(y)))
            if c.sum() > 0:
                self._w = {n: float(v / c.sum()) for n, v in zip(self.parts, c)}
        except Exception:  # noqa: BLE001 — fixed weights are fine
            pass

    # ------------------------------------------------------------ public
    def fit(self, ds: list[dict], scores: list[float], subs: list | None = None,
            unlabelled: list[str] | None = None, sev: list | None = None) -> bool:
        """Train on judged accounts. `subs`: the judge's four sub-scores per account (optional); `unlabelled`:
        texts of unjudged candidates, which only shape the vocabulary and latent topics; `sev`: the judge's
        severity rating (0-3, None where it gave none)."""
        import numpy as np
        if len(ds) < MIN_LABELS:
            return False
        self.n_target = len(ds)
        y = np.asarray(scores, float)
        num = np.asarray([numeric(d) + (style(d) if self._sk else []) for d in ds], float)
        self._mu, self._sd = num.mean(0), num.std(0) + 1e-6
        self.heur_corr = rank_corr([d.get("diamond_pre", 0.0) for d in ds], y)
        if not self._sk:
            return self._fit_numpy(ds, y)
        S = None
        if subs is not None and len(subs) == len(ds):
            S = np.nan_to_num(np.asarray(subs, float))
            if S.ndim != 2 or not S.any():
                S = None
        extra = [t for t in (unlabelled or []) if t][:MAX_UNLABELLED]
        self._fit_vectorisers([(d.get("text") or "")[:TEXT_CHARS] for d in ds] + [t[:TEXT_CHARS] for t in extra])
        D = self._dense(ds)
        X = self._sparse(ds, D)
        C = self._chars(ds)
        V = None
        if sev is not None and len(sev) == len(ds):
            V = np.asarray([np.nan if v is None else float(v) for v in sev], float)
            if (~np.isnan(V)).sum() < SEV_MIN:
                V = None
        # out-of-fold predictions: how well it ranks unseen accounts, and how to put the parts on one scale
        k = 4 if len(ds) >= 80 else 3
        fold = np.random.default_rng(0).permutation(len(ds)) % k
        oof: dict = {}
        for f in range(k):
            te, tr = np.where(fold == f)[0], np.where(fold != f)[0]
            got = self._part_preds(self._fit_parts(X[tr], D[tr], y[tr], None if S is None else S[tr],
                                                   None if C is None else C[tr], None if V is None else V[tr]),
                                   X[te], D[te], None if C is None else C[te])
            for name, p in got.items():
                oof.setdefault(name, np.zeros(len(ds)))[te] = p
        self.parts = [n for n in ("text", "parts", "cues", "chars", "sev") if n in oof]
        self._z = {n: (float(oof[n].mean()), float(oof[n].std() + 1e-9)) for n in self.parts}
        self.sev_corr = None
        if "sev" in oof and V is not None:
            m = ~np.isnan(V)
            self.sev_corr = rank_corr(oof["sev"][m], V[m])
        self._learn_weights(oof, y)
        self._cal = (0.0, 1.0)
        zb = self._blend(oof)
        b = float(np.cov(zb, y, bias=True)[0, 1] / (zb.var() + 1e-9))
        self._cal = (float(y.mean() - b * zb.mean()), b)
        blended = self._blend(oof)
        # v12: equating. The blend is squeezed towards the middle (regression always is); mapping its quantiles onto
        # the judge's own grade quantiles puts predictions on the judge's scale, so "predicted 9+" means roughly the
        # same share of posts as the judge's 9+. Ranking is unchanged.
        qs = np.linspace(0, 1, 201)
        self._eq = (np.quantile(blended, qs), np.quantile(y, qs))
        self.cv_corr = rank_corr(blended, y)
        self.top20 = top_recall(blended, y)
        self._fitted = self._fit_parts(X, D, y, S, C, V)
        self.trained, self.n = True, len(ds)
        self.kind = " + ".join(PART_NAMES[n] for n in self.parts)
        return True

    def _fit_numpy(self, ds, y) -> bool:
        import numpy as np
        X = np.hstack([self._dense(ds), np.ones((len(ds), 1))])
        lam = 3.0 * np.eye(X.shape[1])
        lam[-1, -1] = 0.0
        k = 4 if len(ds) >= 80 else 3
        fold = np.random.default_rng(0).permutation(len(ds)) % k
        oof = np.zeros(len(ds))
        for f in range(k):
            te, tr = fold == f, fold != f
            oof[te] = X[te] @ np.linalg.solve(X[tr].T @ X[tr] + lam, X[tr].T @ y[tr])
        self.cv_corr, self.top20 = rank_corr(oof, y), top_recall(oof, y)
        self._model = np.linalg.solve(X.T @ X + lam, X.T @ y)
        self.trained, self.n, self.kind, self.parts = True, len(ds), "cues only", []
        return True

    def predict(self, ds: list[dict]) -> list[float]:
        if not ds:
            return []
        if not self.trained:
            return [fallback(d) for d in ds]
        import numpy as np
        D = self._dense(ds)
        if not self._sk:
            p = np.hstack([D, np.ones((len(ds), 1))]) @ self._model
        else:
            p = self._blend(self._part_preds(self._fitted, self._sparse(ds, D), D, self._chars(ds)))
        return [float(v) for v in np.clip(p, 1.0, 10.0)]

    def predict_grade(self, ds: list[dict]) -> list[float]:
        """Predictions on the judge's own scale (equated; same order as predict). Before training: predict()."""
        p = self.predict(ds)
        if not p or self._eq is None:
            return p
        import numpy as np
        x, g = self._eq
        x = np.maximum.accumulate(x)            # interpolation needs a non-decreasing grid
        return [float(v) for v in np.clip(np.interp(p, x, g), 1.0, 10.0)]

    def predict_severity(self, ds: list[dict]) -> list[float] | None:
        """Predicted severity of the episode (0-3), or None if the model has no severity part."""
        if not ds or not self.trained or "sev" not in self._fitted:
            return None
        import numpy as np
        p = self._fitted["sev"].predict(self._sparse(ds, self._dense(ds)))
        return [float(v) for v in np.clip(p, 0.0, 3.0)]

    def summary(self) -> str:
        if not self.trained:
            return "learner: not trained yet (using the rule-based shortlist)"
        c = "?" if self.cv_corr is None else f"{self.cv_corr:.2f}"
        h = "?" if self.heur_corr is None else f"{self.heur_corr:.2f}"
        t = "" if self.top20 is None else f"; {self.top20:.0%} of 9+ posts land in its top fifth"
        if self.sev_corr is not None:
            t += f"; severity predicted at {self.sev_corr:.2f}"
        return (f"learner ({self.kind}): trained on {self.n:,} judged posts; ranks them at {c} vs {h} for the "
                f"rule-based score{t}")
