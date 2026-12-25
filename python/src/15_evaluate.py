"""Frozen chronological benchmark. Run beside 10_features.py from the repo root."""
import argparse
import getpass
import hashlib
import importlib
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import psycopg
import xgboost
from sklearn.metrics import average_precision_score, roc_auc_score

src = importlib.import_module("10_features")
KEY = "ealaxi/paysim1-v1"
NAME, VERSION = "intellirisk_xgb", "paysim-100k-v1"
THRESHOLD = 0.012499536387622356
FIELDS = ["log1p_amount", "CASH_IN", "DEBIT", "PAYMENT", "TRANSFER",
          "log1p_origin_balance", "zero_balance", "amount_exceeds_balance"]
ROOT = Path("data/processed")
MODEL = ROOT / "15_xgb_v1.ubj"
REPORT = ROOT / "15_evaluation.json"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def fetch(db, start, end):
    rows = db.execute("""SELECT t.transaction_id,tt.type_name,t.amount,
        t.origin_balance_before,t.actual_is_fraud
        FROM public.transactions t JOIN public.transaction_types tt USING(transaction_type_id)
        WHERE dataset_key=%s AND step BETWEEN %s AND %s ORDER BY step, source_row""",
        (KEY,start,end)).fetchall()
    require(rows, "Empty period")
    ids,types,amount,bal,labels = zip(*rows)
    require(set(labels)=={False,True}, "Missing labels or single-class period")
    f = src.features(types,amount,bal)
    X = np.column_stack([f["balance"],np.asarray(amount)>np.asarray(bal)])
    return ids,X,np.asarray(labels,int),f["balance_and_gap"][:,-1].astype(bool)


def train(X,y):
    return xgboost.XGBClassifier(n_estimators=150,max_depth=4,learning_rate=.08,
        tree_method="hist",eval_metric="logloss",random_state=42,n_jobs=2).fit(X,y)


def counts(y,flags):
    tp = int(y[flags].sum())
    fp = int(flags.sum())-tp
    fn = int(y.sum())-tp
    return dict(alerts=tp+fp,found=tp,false_alerts=fp,missed=fn,
                true_negatives=len(y)-tp-fp-fn,precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn),f2=5*tp/(5*tp+4*fn+fp))


def scores(model,X):
    return model.predict_proba(X)[:,1].astype(float)


def save_reload(model,path,X):
    raw = bytes(model.get_booster().save_raw(raw_format="ubj"))
    if path.exists():
        require(path.read_bytes()==raw, "Existing model differs. Preserve it and use a new version.")
    else:
        with path.open("xb") as f:
            f.write(raw)
    loaded = xgboost.XGBClassifier()
    loaded.load_model(path)
    require(np.array_equal(scores(loaded,X),scores(model,X)), "Model round-trip failed")
    return loaded,hashlib.sha256(raw).hexdigest()


def evaluate(db,ref):
    require(ref["models"]["xgb"]["validation_tuned"]["threshold"]==THRESHOLD,
            "Module 14 threshold mismatch")
    _,X,y,_ = fetch(db,1,432)
    _,V,v,_ = fetch(db,433,576)
    require((len(y),sum(y),len(v),sum(v))==(94411,77,3048,15),"Unexpected split")
    model = train(X,y)
    vs = scores(model,V)
    check = counts(v,vs>=THRESHOLD)
    require(check["alerts"]==25 and check["found"]==15 and
            abs(average_precision_score(v,vs)-ref["models"]["xgb"]["ap"])<1e-7,
            "Validation results did not reproduce. Reserved period not queried.")
    model,digest = save_reload(model,MODEL,V)
    info = dict(model=NAME,version=VERSION,threshold=THRESHOLD,sha256=digest,
                xgboost=xgboost.__version__,features=FIELDS,train_rows=len(y),
                validation=check,trained_at=datetime.now(timezone.utc).isoformat())
    if REPORT.exists():
        old = json.loads(REPORT.read_text())
        require(old["sha256"]==digest,"Existing report belongs to another model")
        info["trained_at"] = old["trained_at"]
    # Holdout first accessed after validation and serialization. No threshold search here.
    ids,T,t,exact = fetch(db,577,2147483647)
    require(len(t)==2541,"Unexpected reserved sample")
    p = scores(model,T)
    info["test"] = dict(rows=len(t),fraud=int(t.sum()),ap=float(average_precision_score(t,p)),
                        roc_auc=float(roc_auc_score(t,p)),**counts(t,p>=THRESHOLD))
    info["exact_rule_test"] = counts(t,exact)
    if REPORT.exists():
        require(old==info,"Existing report differs. Do not overwrite a previous evaluation.")
    else:
        REPORT.write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")
    return info,ids,p


def publish(db,info,ids,p):
    # One version, one historical batch. Never issue live alerts here.
    db.execute("SELECT pg_advisory_xact_lock(752074215)")
    db.execute("""INSERT INTO public.model_versions
      (model_name,version,algorithm,decision_threshold,trained_at,metrics)
      VALUES (%s,%s,'XGBoost',%s,%s,%s::jsonb)
      ON CONFLICT (model_name,version) DO NOTHING""",
      (NAME,VERSION,THRESHOLD,info["trained_at"],json.dumps(info,allow_nan=False)))
    mid,threshold,metrics = db.execute("""SELECT model_version_id,decision_threshold,metrics
      FROM public.model_versions WHERE model_name=%s AND version=%s""",(NAME,VERSION)).fetchone()
    require(metrics==info and threshold==THRESHOLD,"Version conflict")
    query = """SELECT transaction_id,fraud_probability,threshold_used,predicted_is_fraud
               FROM public.fraud_predictions WHERE model_version_id=%s ORDER BY transaction_id"""
    existing = db.execute(query,(mid,)).fetchall()
    if not existing:
        with db.cursor().copy("""COPY public.fraud_predictions
          (transaction_id,model_version_id,fraud_probability,threshold_used) FROM STDIN""") as copy:
            for tid,s in zip(ids,p,strict=True):
                copy.write_row((int(tid),mid,float(s),THRESHOLD))
    expected = sorted((int(i),float(s),THRESHOLD,bool(s>=THRESHOLD)) for i,s in zip(ids,p,strict=True))
    require(db.execute(query,(mid,)).fetchall()==expected,"Stored predictions differ; rolling back")
    return ("Already saved" if existing else "Inserted"),mid,len(expected)


def test():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(500,8))
    y = (x[:,0]>1).astype(int)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/"model.ubj"
        model = train(x,y)
        save_reload(model,path,x)
        save_reload(model,path,x)
    r = counts(np.array([1,1,0,0]),np.array([THRESHOLD,0,.8,0])>=THRESHOLD)
    require(r["f2"]==.5 and r["false_alerts"]==1,"Metrics failed")
    print("PASS: model save/reload, repeat save, threshold equality and F2.")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--self-test",action="store_true")
    modes.add_argument("--publish",action="store_true")
    args = parser.parse_args()
    if args.self_test:
        test()
    else:
        ref = json.loads((ROOT/"13_14_thresholds.json").read_text())
        with psycopg.connect(host="localhost",dbname="intellirisk",user="intellirisk_user",
                             password=getpass.getpass("IntelliRisk database password: ")) as db:
            db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
            if not args.publish:
                db.execute("SET TRANSACTION READ ONLY")
            info,ids,p = evaluate(db,ref)
            if args.publish:
                status,mid,n = publish(db,info,ids,p)
        print(json.dumps(info,indent=2))
        print("Saved",MODEL,REPORT)
        if args.publish:
            print(f"{status}: model_version_id={mid}, {n} verified predictions.")
        else:
            print("Local results only.")
