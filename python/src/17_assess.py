"""Read Module 16 evidence, optionally persist verified historical assessments.
Run from IntelliRisk root. --batch uses libpq credentials such as ~/.pgpass.
"""
import argparse
import getpass
import importlib
import json
import math
from pathlib import Path

import psycopg

DDL = """
CREATE TABLE IF NOT EXISTS public.risk_assessments (
 prediction_id bigint REFERENCES public.fraud_predictions(prediction_id),
 statistics_snapshot text NOT NULL,
 policy_version text NOT NULL,
 evidence jsonb NOT NULL,
 created_at timestamptz NOT NULL DEFAULT now(),
 PRIMARY KEY (prediction_id, statistics_snapshot, policy_version)
)"""
POLICY = "frozen-xgb-context-v1"


def evidence(row):
    shap = {k[5:]:float(v) for k,v in row.items() if k.startswith("shap_")}
    if len(shap)!=8 or not math.isclose(sum(shap.values())+row["base_margin"],
            row["raw_margin"],rel_tol=1e-5,abs_tol=5e-5):
        raise ValueError("Unexpected TreeSHAP contributions")
    top = sorted(shap,key=lambda key:abs(shap[key]),reverse=True)[:3]
    return dict(type_name=row["type_name"], base_margin=row["base_margin"],
                raw_margin=row["raw_margin"],shap_log_odds=shap,
                strongest_features=top,
                retrospective_type_fraud_pct=row["retrospective_type_fraud_pct"])


def publish(db,cases,summary):
    mid = summary["model_version_id"]
    snapshot = summary["statistics_snapshot"]
    db.execute("SELECT pg_advisory_xact_lock(752074217)")
    db.execute(DDL)
    rows = db.execute("""SELECT transaction_id,prediction_id,fraud_probability,
            predicted_is_fraud,threshold_used FROM public.fraud_predictions
            WHERE model_version_id=%s FOR SHARE""",(mid,)).fetchall()
    by_id = {r[0]:r[1:] for r in rows}
    if not len(by_id)==len(rows)==len(cases) or not rows:
        raise ValueError("Prediction count mismatch")
    expected = {}
    for case in cases:
        pid,score,flag,threshold = by_id[case["transaction_id"]]
        if (score,flag,threshold)!=(case["score"],case["flag"],summary["threshold"]):
            raise ValueError("Prediction changed since audit")
        expected[pid] = evidence(case)
    if len(expected)!=len(rows):
        raise ValueError("Duplicate case")
    db.execute("CREATE TEMP TABLE staged_assessments(pid bigint PRIMARY KEY, data jsonb) ON COMMIT DROP")
    with db.cursor().copy("COPY staged_assessments FROM STDIN") as copy:
        for pid,item in expected.items():
            copy.write_row((pid,json.dumps(item,allow_nan=False)))
    inserted = db.execute("""INSERT INTO public.risk_assessments
         (prediction_id,statistics_snapshot,policy_version,evidence)
         SELECT pid,%s,%s,data FROM staged_assessments ON CONFLICT DO NOTHING""",
         (snapshot,POLICY)).rowcount
    result = db.execute("""SELECT a.prediction_id,a.evidence
        FROM public.risk_assessments a JOIN public.fraud_predictions p USING(prediction_id)
        WHERE p.model_version_id=%s AND a.statistics_snapshot=%s AND a.policy_version=%s""",
        (mid,snapshot,POLICY)).fetchall()
    if dict(result)!=expected:
        raise ValueError("Evidence conflict. No existing record was overwritten.")
    return inserted


def self_test():
    row = dict(type_name="TRANSFER",base_margin=-4.,raw_margin=-2.,
               retrospective_type_fraud_pct=.72,actual=1,outcome="TP")
    row.update({"shap_"+str(i):float(i==2)*2 for i in range(8)})
    result = evidence(row)
    assert result["strongest_features"][0]=="2"
    assert "actual" not in result and "outcome" not in result
    row["actual"]=0
    assert evidence(row)==result
    row["raw_margin"]=10.
    try:
        evidence(row)
    except ValueError:
        print("PASS: explanation ranking, label exclusion and inconsistent margin rejection.")
    else:
        raise AssertionError("Invalid margin accepted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--publish",action="store_true")
    parser.add_argument("--batch",action="store_true",help="No password prompt")
    opts = parser.parse_args()
    if opts.self_test:
        return self_test()
    explain = importlib.import_module("16_explain")
    connection = dict(host="localhost",user="intellirisk_user",dbname="intellirisk",connect_timeout=10)
    if not opts.batch:
        connection["password"]=getpass.getpass("IntelliRisk database password: ")
    with psycopg.connect(**connection) as db:
        # Module 16 starts a read-only snapshot and reproduces all scores.
        cases,summary = explain.load(db)
        db.commit()
        for c in cases:
            evidence(c)
        if opts.publish:
            inserted=publish(db,cases,summary)
    # Build a short review queue with one row per flagged record.
    import csv
    destination = Path("data/processed/17_review.csv")
    selected = sorted((c for c in cases if c["flag"]),key=lambda c:-c["score"])
    temp=destination.with_suffix(".tmp")
    with temp.open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f)
        writer.writerow(["transaction_id","type","model_score","strongest_feature","shap_log_odds",
                         "retrospective_type_fraud_pct"])
        for c in selected:
            feature=evidence(c)["strongest_features"][0]
            writer.writerow([c["transaction_id"],c["type_name"],c["score"],feature,
                             c["shap_"+feature],c["retrospective_type_fraud_pct"]])
    temp.replace(destination)
    print("Verified:",len(cases),"| Model flags:",len(selected),"| Unflagged:",len(cases)-len(selected))
    print("New assessments:",inserted if opts.publish else "dry run")
    print("Saved",destination)


if __name__=="__main__":
    main()
