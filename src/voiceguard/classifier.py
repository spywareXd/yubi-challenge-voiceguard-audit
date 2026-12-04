"""Layer 2: a small, fast text classifier for threats, coercion and insults.

Keyword lists break on paraphrase ("we'll sort you out" has no bad words), so
this is a learned model instead: TF-IDF over word 1-2 grams plus character
3-5 grams (robust to ASR misspellings), then logistic regression with sigmoid
calibration so the scores can be thresholded as probabilities.

It is trained only on the TRAIN phrase pool. Calls used for evaluation are
built from HELDOUT templates the model never saw.
"""

from __future__ import annotations

import pickle
import random
from pathlib import Path

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from voiceguard.normalize import normalize
from voiceguard.synth import phrases as P

DEFAULT_MODEL_PATH = Path("artifacts/abuse_model.pkl")

_FILLERS_PRE = ["", "", "listen ", "sir ", "madam ", "see ", "okay so ", "look "]
_FILLERS_POST = ["", "", " okay", " understand", " sir", " madam", " got it"]


def _augment(texts: list[str], rng: random.Random, copies: int) -> list[str]:
    out = []
    for t in texts:
        for _ in range(copies):
            words = t.split()
            # crude ASR noise: occasionally drop or duplicate a word
            if len(words) > 4 and rng.random() < 0.3:
                k = rng.randrange(len(words))
                if rng.random() < 0.5:
                    del words[k]
                else:
                    words.insert(k, words[k])
            out.append(rng.choice(_FILLERS_PRE) + " ".join(words) + rng.choice(_FILLERS_POST))
    return out


def training_corpus(split: str = "train", seed: int = 0) -> tuple[list[str], np.ndarray]:
    rng = random.Random(seed)
    pos = P.render_all(P.ABUSIVE[split])
    neg_base = (
        P.BENIGN_AGENT[split] + P.CLOSING + P.OPT_OUT_ACK + P.TRANSFER_ACK
        + P.THIRD_PARTY_CLEAN + P.OPENING_RECORDING
        + [t.format(agent="priya", lender="the bank") for t in P.OPENING_AI]
        + [t.format(name="mr sharma") for t in P.VERIFY_REQUEST]
        + [t.format(emi="rs 4500", due="5th march", outstanding="rs 50000") for t in P.PURPOSE]
        + [t.format(amount="rs 4500") for t in P.THIRD_PARTY_LEAK]
        + [t.format(card="4111 1111 1111 1111") for t in P.PII_CARD]
        + [t.format(last4="1234", ref="98765 43210", phone="1800 123 456")
           for t in P.SAFE_REFERENCE]
        + P.BORROWER_SMALLTALK[split] + P.OPT_OUT[split] + P.HUMAN_REQUEST[split]
    )
    # abuse is rare in real traffic, so train at roughly 1 positive : 6 negatives
    # instead of reweighting to 50/50; calibrated scores then lean conservative
    pos_aug = _augment(pos, rng, 2)
    neg_copies = max(2, 6 * len(pos_aug) // max(1, len(neg_base)))
    neg_aug = _augment(neg_base, rng, neg_copies)
    texts = [normalize(t) for t in pos_aug + neg_aug]
    labels = np.array([1] * len(pos_aug) + [0] * len(neg_aug))
    return texts, labels


class AbuseModel:
    def __init__(self, pipeline: Pipeline):
        self.pipeline = pipeline

    @classmethod
    def train(cls, seed: int = 0) -> AbuseModel:
        texts, y = training_corpus("train", seed)
        features = FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                     sublinear_tf=True, min_df=2, max_features=60000)),
        ])
        clf = CalibratedClassifierCV(
            LogisticRegression(C=1.0, max_iter=2000),
            method="sigmoid", cv=3,
        )
        pipe = Pipeline([("features", features), ("clf", clf)])
        pipe.fit(texts, y)
        return cls(pipe)

    def score(self, norm_texts: list[str]) -> np.ndarray:
        if not norm_texts:
            return np.zeros(0)
        return self.pipeline.predict_proba(norm_texts)[:, 1]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.pipeline, f)

    @classmethod
    def load(cls, path: Path) -> AbuseModel:
        with open(path, "rb") as f:
            return cls(pickle.load(f))


def load_or_train(path: Path | None = None) -> AbuseModel:
    path = Path(path or DEFAULT_MODEL_PATH)
    if path.exists():
        return AbuseModel.load(path)
    model = AbuseModel.train()
    model.save(path)
    return model
