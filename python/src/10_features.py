"""IntelliRisk: feature comparison on PaySim (100k sample)."""
import argparse
import getpass
import json
from pathlib import Path

import numpy as np
import psycopg
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Fixed PaySim categories. CASH_OUT is the reference category.
TYPES = ("CASH_OUT", "CASH_IN", "DEBIT", "PAYMENT", "TRANSFER")
TRAIN_END, VAL_END = 18 * 24, 24 * 24


def read_sample():
    with psycopg.connect(host="localhost", dbname="intellirisk", user="intellirisk_user",
                         password=getpass.getpass("IntelliRisk database password: ")) as db:
        with db.transaction():
            db.execute("SET TRANSACTION READ ONLY")
            count = db.execute("SELECT count(*) FROM public.transactions WHERE dataset_key=%s",
                               ("ealaxi/paysim1-v1",)).fetchone()[0]
            if count != 100000:
                raise ValueError("This benchmark expects the 100,000-row Phase 2 sample.")
            # Do not retrieve the held-out period, post-event balances or simulator flags.
            rows = db.execute("""
                SELECT t.step, tt.type_name, t.amount, t.origin_balance_before, t.actual_is_fraud
                FROM public.transactions t JOIN public.transaction_types tt USING(transaction_type_id)
                WHERE t.dataset_key=%s AND t.step<=%s ORDER BY t.step,t.source_row
                """, ("ealaxi/paysim1-v1", VAL_END)).fetchall()
    return rows, count - len(rows)


def features(kinds, amounts, balances):
    """Only transaction request and pre-transaction fields. Use the same function at inference."""
    a = np.asarray(amounts, float)
    b = np.asarray(balances, float)
    if (not np.isfinite(a).all() or not np.isfinite(b).all()
            or (a < 0).any() or (b < 0).any() or not set(kinds)<=set(TYPES)):
        raise ValueError("Review missing, negative, or invalid pre-transaction fields.")
    base = np.column_stack([np.log1p(a)] + [np.asarray(kinds)==k for k in TYPES[1:]])
    # Balance fields may capture PaySim-specific conventions. Compare in stages.
    with_balance = np.column_stack([base, np.log1p(b), b == 0])
    # Use unscaled currency amounts for comparisons. No post-transaction data.
    engineered = np.column_stack([with_balance, np.log1p(abs(b-a)), a>b,
                                   (b>0) & (a==b)])
    return {"baseline":base, "balance":with_balance, "balance_and_gap":engineered}


def benchmark(rows):
    steps, kinds, amounts, balances, labels = zip(*rows)
    step = np.asarray(steps)
    if step.min()<1 or step.max()>VAL_END or not set(labels)<={True,False}:
        raise ValueError("Invalid step, future record or missing fraud label.")
    y = np.asarray(labels, int)
    train = step<=TRAIN_END
    val = ~train
    report = {}
    for key, mask in (("train",train),("validation",val)):
        if set(y[mask])!={0,1}:
            raise ValueError(key+" requires both labels.")
        report[key] = {"rows":int(mask.sum()),"fraud":int(y[mask].sum())}
    for name,X in features(kinds,amounts,balances).items():
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        model.fit(X[train], y[train])
        scores = model.decision_function(X[val])
        ap = float(average_precision_score(y[val],scores))
        # Fixed illustrative alert budget. Include ties at the boundary.
        threshold = np.sort(scores)[-min(50,len(scores))]
        selected = scores>=threshold
        hits = int(y[val][selected].sum())
        report[name] = dict(average_precision=ap, roc_auc=float(roc_auc_score(y[val],scores)),
                            alerts=int(selected.sum()), fraud_found=hits,
                            false_alerts=int(selected.sum())-hits)
    return report


def self_test():
    x = features(["TRANSFER"]*3,[10,5,0],[10,0,0])["balance_and_gap"]
    assert x[:,-1].tolist()==[1,0,0] and x[:,-2].tolist()==[0,1,0]
    rows = [(s,TYPES[i%5],i+1,100-i,i%9==0) for s in (1,432,433,576) for i in range(30)]
    out = benchmark(rows)
    assert out["train"]["rows"]==out["validation"]["rows"]==60
    for name in ("baseline","balance","balance_and_gap"):
        assert 0<=out[name]["average_precision"]<=1
        assert out[name]["alerts"]>=50
    for bad in [(577,"TRANSFER",10,10,False),(1,"TRANSFER",10,None,False)]:
        try:
            benchmark(rows+[bad])
        except ValueError:
            continue
        raise AssertionError("Invalid row accepted.")
    print("PASS: balance features, time boundaries, missing inputs and three model fits.")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    if parser.parse_args().self_test:
        self_test()
    else:
        rows, reserved = read_sample()
        results = benchmark(rows)
        results["reserved_rows"] = reserved
        path = Path("data/processed")
        previous = json.loads((path/"09_baseline.json").read_text())
        for group in ("train","validation"):
            for key in ("rows","fraud"):
                if previous[group][key]!=results[group][key]:
                    raise ValueError("Split changed since Module 9.")
        if not np.isclose(previous["ordinary"]["average_precision"],results["baseline"]["average_precision"],atol=1e-6):
            raise ValueError("Baseline changed. Check the dataset and package versions.")
        output = json.dumps(results,indent=2,allow_nan=False)
        (path/"10_features.json").write_text(output+"\n", encoding="utf-8")
        print(output)
        print("Saved data/processed/10_features.json")
