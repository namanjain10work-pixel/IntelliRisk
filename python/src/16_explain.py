"""Read-only audit of the IntelliRisk PaySim snapshot. Run beside modules 10 and 15."""
import argparse
import csv
import getpass
import hashlib
import importlib
import json
from pathlib import Path

import numpy as np
import psycopg
import xgboost as xgb

m = importlib.import_module("15_evaluate")


def explain(model, X, stored):
    # TreeSHAP values add to the raw margin, not to a probability.
    matrix = xgb.DMatrix(X)
    booster = model.get_booster()
    scores = booster.predict(matrix)
    raw = booster.predict(matrix, output_margin=True)
    parts = booster.predict(matrix, pred_contribs=True, approx_contribs=False)
    np.testing.assert_allclose(scores, stored, rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(parts.astype(float).sum(axis=1), raw, rtol=1e-5, atol=5e-5)
    return parts[:, :-1], parts[:, -1], raw


def direction_text(values, row):
    # A flagged legitimate record: show strongest upward contribution.
    # A missed fraud: show strongest downward contribution when available.
    idx = int(np.argmax(values) if row["flag"] else np.argmin(values))
    v = values[idx]
    text = "raised" if v>0 else "lowered" if v<0 else "did not change"
    return f"{m.FIELDS[idx]}={row[m.FIELDS[idx]]:.5g} {text} the model margin ({v:+.4f})."


def build(ids, X, y, exact, stored, flags, kinds, rates, model, version_id, snapshot):
    parts, bias, raw = explain(model, X, stored)
    m.require(np.array_equal(stored>=m.THRESHOLD,flags),"Threshold mismatch")
    importance = np.abs(parts).mean(axis=0)
    ranking = {m.FIELDS[i]:float(importance[i]) for i in np.argsort(-importance)}
    cases = []
    for i in range(len(ids)):
        outcome = ("TP" if y[i] else "FP") if flags[i] else ("FN" if y[i] else "TN")
        row = dict(transaction_id=ids[i],model_version_id=version_id,type_name=kinds[i],
                   score=float(stored[i]),flag=bool(flags[i]),actual=int(y[i]),outcome=outcome,
                   exact_balance=bool(exact[i]), retrospective_type_fraud_pct=rates[kinds[i]],
                   base_margin=float(bias[i]),raw_margin=float(raw[i]))
        row.update(zip(m.FIELDS,map(float,X[i])))
        row.update(("shap_"+k,float(v)) for k,v in zip(m.FIELDS,parts[i]))
        if outcome in ("FP","FN"):
            row["review"] = direction_text(parts[i],row)
        else:
            row["review"] = ""
        cases.append(row)
    summary = dict(version=m.VERSION,model_version_id=version_id,statistics_snapshot=snapshot,
        rows=len(ids),threshold=m.THRESHOLD,mean_absolute_shap_log_odds=ranking,
        outcome_counts={k:sum(r["outcome"]==k for r in cases) for k in ("TP","FP","FN","TN")},
        notes="SHAP describes score contributions, not causes. Full-sample R rates are retrospective context only.")
    return cases,summary


def load(db):
    db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
    meta = db.execute("""SELECT model_version_id,decision_threshold,metrics FROM public.model_versions
        WHERE model_name=%s AND version=%s""",(m.NAME,m.VERSION)).fetchone()
    m.require(meta is not None,"Publish Module 15 first")
    mid,threshold,info = meta
    m.require(info["features"]==m.FIELDS and threshold==m.THRESHOLD,"Unexpected model configuration")
    raw = m.MODEL.read_bytes()
    m.require(hashlib.sha256(raw).hexdigest()==info["sha256"],"Model hash mismatch")
    model = xgb.XGBClassifier()
    model.load_model(bytearray(raw))
    # Match Module 08's snapshot identifier, avoiding accidental mixing of runs.
    pub = importlib.import_module("08_publish")
    _, rows, _ = pub.prepare()
    snapshot = rows[0][2]
    results = db.execute("""SELECT analysis_name,result_payload FROM public.statistical_results
      WHERE scope_type='sample_snapshot' AND scope_value=%s ORDER BY analysis_name""",(snapshot,)).fetchall()
    m.require(results==[(r[0],json.loads(r[4])) for r in rows],"R snapshot mismatch. Check Module 08 outputs.")
    rates = {r["type_name"]:r["rate_pct"] for r in dict(results)["phase2_03"]["03_fraud_rates"]}
    ids,X,y,exact = m.fetch(db,577,2147483647)
    records = db.execute("""SELECT t.transaction_id,tt.type_name,p.fraud_probability,
      p.predicted_is_fraud,p.threshold_used FROM public.fraud_predictions p
      JOIN public.transactions t ON t.transaction_id=p.transaction_id
      JOIN public.transaction_types tt ON tt.transaction_type_id=t.transaction_type_id
      WHERE p.model_version_id=%s ORDER BY t.step,t.source_row""",(mid,)).fetchall()
    m.require(len(records)==len(ids)==info["test"]["rows"],"Prediction count mismatch")
    keys,kinds,scores,flags,limits = zip(*records)
    m.require(keys==ids and set(limits)=={threshold},"Prediction IDs or thresholds differ")
    cases,summary = build(ids,X,y,exact,np.asarray(scores),np.asarray(flags),kinds,rates,model,mid,snapshot)
    m.require(list(summary["outcome_counts"].values())==[info["test"][k] for k in
             ("found","false_alerts","missed","true_negatives")],"Labels differ from frozen evaluation")
    return cases,summary


def save(cases,summary,root):
    for filename, records in [("16_explanations.csv",cases),
            ("16_errors.csv",[r for r in cases if r["outcome"] in ("FP","FN")])]:
        with (root/filename).open("w",encoding="utf-8",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(cases[0]))
            writer.writeheader()
            writer.writerows(records)
    (root/"16_summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")


def test():
    import tempfile
    rng=np.random.default_rng(42)
    X=rng.normal(size=(300,8))
    y=(X[:,0]>1).astype(int)
    model=m.train(X,y)
    scores=m.scores(model,X)
    model.load_model(bytearray(model.get_booster().save_raw(raw_format="ubj")))
    flags=scores>=m.THRESHOLD
    labels=flags.astype(int)
    labels[0]=1-labels[0]
    cases,summary=build(range(len(y)),X,labels,flags,scores,flags,["TRANSFER"]*len(y),
                        {"TRANSFER":.7},model,1,"demo")
    with tempfile.TemporaryDirectory() as tmp:
        save(cases,summary,Path(tmp))
        with (Path(tmp)/"16_errors.csv").open() as f:
            assert len(list(csv.DictReader(f)))==1
    print("PASS: saved model, score reproduction, TreeSHAP sums and error export.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    if parser.parse_args().self_test:
        test()
    else:
        with psycopg.connect(host="localhost",dbname="intellirisk",user="intellirisk_user",
                             password=getpass.getpass("IntelliRisk database password: ")) as db:
            cases,summary=load(db)
        save(cases,summary,m.ROOT)
        print(json.dumps(summary,indent=2))
        print("Saved 16_explanations.csv, 16_errors.csv and 16_summary.json in data/processed/")
