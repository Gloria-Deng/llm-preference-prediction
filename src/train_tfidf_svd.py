"""Pairwise TF-IDF + TruncatedSVD + regularized linear baseline for LLM preference prediction."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


def parse_dialogue(col: pd.Series) -> list[str]:
    out = []
    for raw in col.fillna(""):
        try:
            items = json.loads(raw)
            out.append("\n".join(str(x) for x in items) if isinstance(items, list) else str(raw))
        except Exception:
            out.append(str(raw))
    return out


def length_features(prompts: list[str], res_a: list[str], res_b: list[str]) -> np.ndarray:
    la = np.array([len(s) for s in res_a], dtype=np.float32)
    lb = np.array([len(s) for s in res_b], dtype=np.float32)
    lp = np.array([len(s) for s in prompts], dtype=np.float32)
    wa = np.array([len(s.split()) for s in res_a], dtype=np.float32)
    wb = np.array([len(s.split()) for s in res_b], dtype=np.float32)
    return np.column_stack([
        np.log1p(lp),
        np.log1p(la),
        np.log1p(lb),
        np.log1p(la) - np.log1p(lb),
        (la - lb) / np.maximum(la + lb, 1.0),
        np.log1p(wa) - np.log1p(wb),
        (wa - wb) / np.maximum(wa + wb, 1.0),
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("outputs/tfidf_baseline.csv"))
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    train = pd.read_csv(args.data_dir / "train.csv")
    test = pd.read_csv(args.data_dir / "test.csv")
    y = train[["winner_model_a", "winner_model_b", "winner_tie"]].to_numpy().argmax(axis=1)

    tr_p, tr_a, tr_b = parse_dialogue(train["prompt"]), parse_dialogue(train["response_a"]), parse_dialogue(train["response_b"])
    te_p, te_a, te_b = parse_dialogue(test["prompt"]), parse_dialogue(test["response_a"]), parse_dialogue(test["response_b"])

    tr_txt = [f"{p} [A] {a} [B] {b}" for p, a, b in zip(tr_p, tr_a, tr_b)]
    te_txt = [f"{p} [A] {a} [B] {b}" for p, a, b in zip(te_p, te_a, te_b)]

    vec = TfidfVectorizer(max_features=80000, ngram_range=(1, 2), sublinear_tf=True, min_df=3)
    X_tr_sp = vec.fit_transform(tr_txt)
    X_te_sp = vec.transform(te_txt)

    svd = TruncatedSVD(n_components=128, random_state=42)
    X_tr_dense = np.hstack([svd.fit_transform(X_tr_sp), length_features(tr_p, tr_a, tr_b)])
    X_te_dense = np.hstack([svd.transform(X_te_sp), length_features(te_p, te_a, te_b)])

    scaler = StandardScaler()
    X_tr = hstack([X_tr_sp, scaler.fit_transform(X_tr_dense)]).tocsr()
    X_te = hstack([X_te_sp, scaler.transform(X_te_dense)]).tocsr()

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=42)
    oof = np.zeros((len(train), 3), dtype=np.float64)
    preds = np.zeros((len(test), 3), dtype=np.float64)
    for tr_idx, va_idx in skf.split(X_tr, y):
        clf = LogisticRegression(C=1.5, max_iter=500)
        clf.fit(X_tr[tr_idx], y[tr_idx])
        oof[va_idx] = clf.predict_proba(X_tr[va_idx])
        preds += clf.predict_proba(X_te) / args.folds

    print(f"5-Fold OOF log_loss: {log_loss(y, oof):.5f}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "id": test["id"],
        "winner_model_a": preds[:, 0],
        "winner_model_b": preds[:, 1],
        "winner_tie": preds[:, 2],
    }).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
