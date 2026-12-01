#!/usr/bin/env python3
"""Cross-validate a model-identity prior recovered from public LMSYS pair metadata."""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold


def parse_list(value):
    import json as _json
    try:
        x = _json.loads(value)
        return [str(v) for v in x] if isinstance(x, list) else [str(x)]
    except Exception:
        return [str(value)]


def load_train(path):
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            y = int(np.asarray([row["winner_model_a"], row["winner_model_b"], row["winner_tie"]], float).argmax())
            turns = parse_list(row["prompt"])
            group = hashlib.sha256(" ".join(turns[0].casefold().split()).encode()).hexdigest()
            rows.append({"id": row["id"], "model_a": row["model_a"], "model_b": row["model_b"],
                         "y": y, "group": group})
    return rows


def recovered_identity(item):
    for name in ("full", "full_swap", "pair", "pair_swap"):
        found = item.get(name, [])
        identities = {(x["model_a"], x["model_b"]) for x in found}
        if len(identities) == 1:
            ma, mb = next(iter(identities))
            if name.endswith("_swap"):
                ma, mb = mb, ma
            return ma, mb, name
    return None, None, "missing"


def features(ma, mb):
    return {"ma": ma, "mb": mb, "pair": ma + "||" + mb,
            "same": "same" if ma == mb else "different"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--overlap-rows", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--dry-gemma")
    ap.add_argument("--dry-llama")
    args = ap.parse_args()
    train_rows = load_train(args.train)
    by_id = {x["id"]: x for x in train_rows}
    overlap = json.loads(Path(args.overlap_rows).read_text(encoding="utf-8"))
    records = []
    for item in overlap:
        source = by_id.get(item["id"])
        if source is None:
            continue
        ma, mb, kind = recovered_identity(item)
        if ma is None:
            continue
        records.append({**source, "recovered_a": ma, "recovered_b": mb, "match_kind": kind,
                        "identity_correct": (ma, mb) == (source["model_a"], source["model_b"])})
    if not records:
        raise SystemExit("NO_RECOVERED_IDENTITIES")
    y = np.asarray([x["y"] for x in records])
    groups = np.asarray([x["group"] for x in records])
    dicts = [features(x["recovered_a"], x["recovered_b"]) for x in records]
    vectorizer = DictVectorizer()
    X = vectorizer.fit_transform(dicts)
    splitter = GroupKFold(n_splits=5)
    folds = list(splitter.split(X, y, groups))
    prior = np.bincount(y, minlength=3).astype(float) + 1.0
    prior /= prior.sum()
    baseline = np.tile(prior, (len(y), 1))
    metrics = {
        "covered_rows": len(records),
        "identity_accuracy": float(np.mean([x["identity_correct"] for x in records])),
        "match_kind_counts": dict(collections.Counter(x["match_kind"] for x in records)),
        "global_prior_log_loss": float(log_loss(y, baseline, labels=[0, 1, 2])),
        "arms": {},
    }
    best_name, best_loss, best_oof = None, float("inf"), None
    for c in (0.03, 0.1, 0.3, 1.0, 3.0, 10.0):
        oof = np.zeros((len(y), 3), float)
        for tr, va in folds:
            model = LogisticRegression(C=c, max_iter=1000, solver="lbfgs")
            model.fit(X[tr], y[tr])
            oof[va] = model.predict_proba(X[va])
        loss = float(log_loss(y, oof, labels=[0, 1, 2]))
        metrics["arms"][f"identity_C{c}"] = {"log_loss": loss}
        if loss < best_loss:
            best_name, best_loss, best_oof = f"identity_C{c}", loss, oof
    metrics["best_arm"] = best_name
    metrics["best_log_loss"] = best_loss

    if args.dry_gemma and args.dry_llama:
        sampled = __import__("pandas").read_csv(args.train).sample(n=len(np.load(args.dry_gemma)), random_state=0)
        positions = {str(row.id): i for i, row in enumerate(sampled.itertuples())}
        g = np.load(args.dry_gemma)
        l = np.load(args.dry_llama)
        content = []
        usable = []
        usable_records = []
        for i, rec in enumerate(records):
            pos = positions.get(rec["id"])
            if pos is None:
                continue
            p = 0.6 * g[pos] + 0.4 * l[pos]
            p = np.clip(p, 1e-6, 1.0) ** (1 / 0.9)
            p /= p.sum()
            content.append(p)
            usable.append(i)
            usable_records.append(rec)
        content = np.asarray(content)
        yy = y[usable]
        identity = best_oof[usable]
        metrics["dry_content_in_sample"] = {"rows": len(usable), "log_loss": float(log_loss(yy, content, labels=[0, 1, 2])),
                                             "caveat": "Gemma/Llama checkpoints were trained on these rows; this is a complementarity proxy, not an honest content OOF."}
        for w in (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5):
            blend = (1 - w) * content + w * identity
            metrics["arms"][f"dry_blend_identity_{w}"] = {"log_loss": float(log_loss(yy, blend, labels=[0, 1, 2]))}
        best_oof = best_oof[usable]
        y = yy
    output_records = usable_records if args.dry_gemma and args.dry_llama else records
    np.savez_compressed(str(Path(args.output).with_suffix(".npz")), p=best_oof, y=y,
                        ids=np.asarray([x["id"] for x in output_records[:len(y)]]))
    Path(args.output).write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
