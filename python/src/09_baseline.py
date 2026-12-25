"""IntelliRisk: chronological, validation-only PaySim benchmark (100k sample)."""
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
                SELECT t.step, tt.type_name, t.amount, t.actual_is_fraud
                FROM public.transactions t JOIN public.transaction_types tt USING(transaction_type_id)
                WHERE t.dataset_key=%s AND t.step<=%s ORDER BY t.step,t.source_row
                """, ("ealaxi/paysim1-v1", VAL_END)).fetchall()
    return rows, count - len(rows)


def benchmark(rows):
    steps, kinds, amounts, labels = zip(*rows)
    step = np.asarray(steps)
    amt = np.asarray(amounts, dtype=float)
    if (not np.isfinite(amt).all() or (amt < 0).any() or not set(kinds)<=set(TYPES)
            or any(v is None for v in labels) or step.min()<1 or step.max()>VAL_END):
        raise ValueError("Bad input or held-out records encountered.")
    y = np.asarray(labels, dtype=int)
    # Only fields available when a transaction is initiated.
    X = np.column_stack([np.log1p(amt)] + [np.asarray(kinds)==k for k in TYPES[1:]])
    train = step <= TRAIN_END
    val = ~train
    report = {}
    for name, mask in (("train",train),("validation",val)):
        if set(y[mask]) != {0,1}:
            raise ValueError(name+" needs both labels.")
        report[name] = dict(rows=int(mask.sum()), fraud=int(y[mask].sum()),
                            first_step=int(step[mask].min()),last_step=int(step[mask].max()))
    report["validation_prevalence"] = float(y[val].mean())
    for name, weight in (("ordinary",None),("balanced","balanced")):
        # Standardization and class weights are learned only from training rows.
        model = make_pipeline(StandardScaler(), LogisticRegression(class_weight=weight,max_iter=2000))
        model.fit(X[train], y[train])
        scores = model.decision_function(X[val])
        report[name] = dict(average_precision=float(average_precision_score(y[val],scores)),
                            roc_auc=float(roc_auc_score(y[val],scores)))
    return report


def self_test():
    rows = [(s,TYPES[i%5],100+i,i%9==0) for s in (1,432,433,576) for i in range(30)]
    report = benchmark(rows)
    assert report["train"]["last_step"]==432 and report["validation"]["first_step"]==433
    assert report["train"]["rows"]==report["validation"]["rows"]==60
    for k in ("ordinary","balanced"):
        assert 0 <= report[k]["average_precision"] <= 1
    try:
        benchmark(rows+[(577,"CASH_OUT",10,False)])
    except ValueError:
        print("PASS: time boundaries, model fitting and held-out row rejection.")
    else:
        raise AssertionError("Future row was accepted.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    if parser.parse_args().self_test:
        self_test()
    else:
        rows, reserved = read_sample()
        results = benchmark(rows)
        results["reserved_rows"] = reserved
        path = Path("data/processed/09_baseline.json")
        path.parent.mkdir(parents=True,exist_ok=True)
        output = json.dumps(results,indent=2,allow_nan=False)
        path.write_text(output+"\n",encoding="utf-8")
        print(output)
        print("Saved",path)
