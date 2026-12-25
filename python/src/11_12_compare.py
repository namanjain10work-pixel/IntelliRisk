"""IntelliRisk modules 11-12. Validation only. Keep beside 10_features.py."""
import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import sklearn
import xgboost
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

m = importlib.import_module("10_features")


def evaluate(y, scores):
    # Same top-50 policy as Module 10, including any ties at the boundary.
    cutoff = np.sort(scores)[-min(50, len(scores))]
    alerts = scores >= cutoff
    tp = int(y[alerts].sum())
    return dict(ap=float(average_precision_score(y, scores)),
                auc=float(roc_auc_score(y, scores)), alerts=int(alerts.sum()),
                found=tp, false_alerts=int(alerts.sum())-tp,
                precision=tp/int(alerts.sum()), recall=tp/int(y.sum()),
                strict_separation=bool(scores[y==1].min()>scores[y==0].max()))


def compare(rows, quick=False):
    steps, kinds, amounts, balances, labels = zip(*rows)
    steps = np.asarray(steps)
    if min(steps)<1 or max(steps)>m.VAL_END or not set(labels)<={True,False}:
        raise ValueError("Unexpected label or held-out record")
    y = np.asarray(labels, int)
    train = steps<=m.TRAIN_END
    val = ~train
    data = m.features(kinds, amounts, balances)
    full = data["balance_and_gap"]
    # Removing only equality still leaves a zero absolute gap as a proxy.
    views = {"balance":data["balance"], "no_equality":full[:,:-1],
             "no_gap":np.delete(full,-3,axis=1),
             "no_exceeds":np.delete(full,-2,axis=1),
             "no_gap_or_equality":full[:,[0,1,2,3,4,5,6,8]], "full":full}
    audit = {}
    for name,mask in (("train",train),("validation",val)):
        if set(y[mask])!={0,1}:
            raise ValueError("Both labels required in "+name)
        hit = mask & (full[:,-1]==1)
        audit[name] = dict(rows=int(mask.sum()),fraud=int(y[mask].sum()),
                           exact_balance_fraud=int(y[hit].sum()),
                           exact_balance_legitimate=int(hit.sum()-y[hit].sum()))
        print(name,audit[name])
    results = {}
    print("Model / features                 AP    ROC-AUC  Alerts  Found  False  Precision  Recall")
    for view, X in views.items():
        models = {"LR":make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000))}
        if view in ("balance","no_gap_or_equality","full"):
            models["RF"] = RandomForestClassifier(n_estimators=8 if quick else 150,
                min_samples_leaf=2,random_state=42,n_jobs=2)
            models["XGB"] = xgboost.XGBClassifier(n_estimators=8 if quick else 150,
                max_depth=4,learning_rate=.08,tree_method="hist",eval_metric="logloss",
                random_state=42,n_jobs=2)
        for key,model in models.items():
            model.fit(X[train],y[train])
            scores = (model.decision_function(X[val]) if key=="LR"
                      else model.predict_proba(X[val])[:,1])
            r = evaluate(y[val],scores)
            name = key+"/"+view
            results[name] = r
            print(f"{name:28s} {r['ap']:7.4f} {r['auc']:8.4f} {r['alerts']:7} {r['found']:6}"
                  f" {r['false_alerts']:6} {r['precision']:10.1%} {r['recall']:7.1%}",flush=True)
    return dict(audit=audit,models=results,sklearn=sklearn.__version__,xgboost=xgboost.__version__)


def test():
    rng = np.random.default_rng(42)
    rows = [(s,m.TYPES[i%5],i+1,i+1 if i%10==0 else int(rng.integers(0,300)),i%10==0)
            for s in (1,432,433,576) for i in range(100)]
    out = compare(rows,True)
    assert len(out["models"])==12 and out["audit"]["validation"]["exact_balance_fraud"]==20
    y = np.array([1]*15+[0]*85)
    r = evaluate(y,np.arange(100)[::-1])
    assert r["ap"]==1 and r["false_alerts"]==35 and r["precision"]==.3
    assert evaluate(y,np.ones(100))["alerts"]==100
    try:
        compare(rows+[(577,"TRANSFER",1,1,True)],True)
    except ValueError:
        print("PASS: synthetic fits, top-50 metrics, ties and reserved-row rejection.")
    else:
        raise AssertionError("Accepted held-out record")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    if parser.parse_args().self_test:
        test()
    else:
        root = Path("data/processed")
        prev = json.loads((root/"10_features.json").read_text())
        rows, reserved = m.read_sample()
        out = compare(rows)
        for group in ("train","validation"):
            for k in ("rows","fraud"):
                if out["audit"][group][k]!=prev[group][k]:
                    raise ValueError("Split changed since Module 10")
        for view,source in (("full","balance_and_gap"),("balance","balance")):
            if not np.isclose(out["models"]["LR/"+view]["ap"],prev[source]["average_precision"]):
                raise ValueError("Module 10 AP did not reproduce")
        out["reserved_rows"] = reserved
        file = root/"11_12_comparison.json"
        file.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        print("Saved",file,"| Reserved rows:",reserved)
