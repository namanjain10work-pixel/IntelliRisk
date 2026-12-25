"""Validation only. Run beside 10_features.py. Never reads held-out transactions."""
import argparse
import importlib
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from xgboost import XGBClassifier

source = importlib.import_module("10_features")


def counts(y, flags):
    tp = int(y[flags].sum())
    k = int(flags.sum())
    return dict(alerts=k, found=tp, false_alerts=k-tp, missed=int(y.sum())-tp,
                precision=tp/k if k else None, recall=tp/int(y.sum()))


def choose(y, scores, budget=50):
    # One threshold per distinct score; ties must stay together.
    p, r, thresholds = precision_recall_curve(y, scores)
    n = len(y)-np.searchsorted(np.sort(scores), thresholds)
    f2 = 5*p[:-1]*r[:-1]/np.maximum(4*p[:-1]+r[:-1],1e-15)
    valid = np.flatnonzero(n<=budget)
    if not len(valid):
        return None
    # Prefer fewer alerts if F2 is tied.
    idx = max(valid, key=lambda i: (f2[i], -n[i]))
    t = float(thresholds[idx])
    return dict(threshold=t, f2=float(f2[idx]), **counts(y,scores>=t))


def analyze(rows, quick=False):
    steps, kinds, amounts, balances, labels = zip(*rows)
    s = np.asarray(steps)
    if min(s)<1 or max(s)>source.VAL_END or not set(labels)<={True,False}:
        raise ValueError("Bad label or reserved transaction")
    train = s<=source.TRAIN_END
    val = ~train
    y = np.asarray(labels,int)
    if any(set(y[mask])!={0,1} for mask in (train,val)):
        raise ValueError("Both periods must contain both labels for evaluation")
    d = source.features(kinds,amounts,balances)
    # Mirror the no_gap_or_equality experiment. No explicit equality or gap.
    X = np.column_stack([d["balance"],np.asarray(amounts)>np.asarray(balances)])
    exact = d["balance_and_gap"][:,-1].astype(bool)
    out = {"exact_rule":{}, "models":{}}
    for name,mask in (("train",train),("validation",val)):
        out[name] = dict(rows=int(mask.sum()),fraud=int(y[mask].sum()))
        out["exact_rule"][name] = counts(y[mask], exact[mask])
    iso = IsolationForest(n_estimators=12 if quick else 200,random_state=42,
                          max_samples=min(1024,int(train.sum())),n_jobs=2)
    iso.fit(X[train])  # No labels; larger negated score means more unusual.
    xgb = XGBClassifier(n_estimators=12 if quick else 150,max_depth=4,learning_rate=.08,
                        tree_method="hist",eval_metric="logloss",random_state=42,n_jobs=2)
    xgb.fit(X[train],y[train])
    for name,score in (("isolation_forest",-iso.score_samples(X[val])),
                       ("xgb",xgb.predict_proba(X[val])[:,1])):
        cutoff = np.sort(score)[-min(50,len(score))]
        out["models"][name] = dict(ap=float(average_precision_score(y[val],score)),
            roc_auc=float(roc_auc_score(y[val],score)),
            top50_with_ties=counts(y[val],score>=cutoff),
            validation_tuned=choose(y[val], score))
    return out


def test():
    rng = np.random.default_rng(42)
    rows = [(s,source.TYPES[i%5],i+1,i+1 if i%10==0 else int(rng.integers(1,300)),i%10==0)
            for s in (1,432,433,576) for i in range(100)]
    results = analyze(rows,True)
    assert results["exact_rule"]["validation"]["found"]==20
    y = np.array([1]*15+[0]*85)
    assert choose(y,np.ones(100)) is None
    assert choose(y,np.arange(100)[::-1])["alerts"]==15
    for model in results["models"].values():
        assert model["validation_tuned"] is None or model["validation_tuned"]["alerts"]<=50
    try:
        analyze(rows+[(577,"TRANSFER",100,100,True)],True)
    except ValueError:
        print("PASS: both models, exact rule, F2, tie handling and reserved-row rejection.")
    else:
        raise AssertionError("Future row accepted")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    if parser.parse_args().self_test:
        test()
    else:
        root = Path("data/processed")
        ref = json.loads((root/"11_12_comparison.json").read_text())
        records, reserved = source.read_sample()
        result = analyze(records)
        result["reserved_rows"] = reserved
        for group in ("train","validation"):
            for key in ("rows","fraud"):
                if result[group][key]!=ref["audit"][group][key]:
                    raise ValueError("Split changed since Module 12")
        if not np.isclose(result["models"]["xgb"]["ap"],ref["models"]["XGB/no_gap_or_equality"]["ap"]):
            raise ValueError("Module 12 XGBoost AP did not reproduce")
        text = json.dumps(result,indent=2,allow_nan=False)
        (root/"13_14_thresholds.json").write_text(text+"\n",encoding="utf-8")
        print(text)
        print("Validation only. null tuned result means no nonempty threshold met the cap.")
