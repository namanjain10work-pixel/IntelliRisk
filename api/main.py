"""IntelliRisk local API. From project root run python api/main.py --check or python api/main.py."""
import argparse
import getpass
import hashlib
import logging
import os
from contextlib import asynccontextmanager
from decimal import Decimal
from pathlib import Path
from typing import Literal

import numpy as np
import psycopg
import uvicorn
import xgboost as xgb
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from psycopg.rows import dict_row
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "data/processed/15_xgb_v1.ubj"
KEY = "ealaxi/paysim1-v1"
POLICY = "frozen-xgb-context-v1"
FEATURES = ["log1p_amount","CASH_IN","DEBIT","PAYMENT","TRANSFER",
            "log1p_origin_balance","zero_balance","amount_exceeds_balance"]
password = None


def connect():
    return psycopg.connect(host=os.getenv("PGHOST","localhost"),
        dbname=os.getenv("PGDATABASE","intellirisk"), user=os.getenv("PGUSER","intellirisk_user"),
        password=password,connect_timeout=5,row_factory=dict_row,
        options="-c default_transaction_read_only=on -c statement_timeout=10000")


def query(sql, args=()):
    with connect() as db:
        return db.execute(sql,args).fetchall()


def single(sql,args=()):
    rows = query(sql,args)
    if not rows:
        raise HTTPException(404,"Record not found in this sample")
    return rows[0]


@asynccontextmanager
async def startup(app):
    meta = single("""SELECT model_version_id,model_name,version,decision_threshold,metrics
      FROM public.model_versions WHERE model_name='intellirisk_xgb' AND version='paysim-100k-v1'""")
    raw = MODEL.read_bytes()
    metrics = meta["metrics"]
    if (hashlib.sha256(raw).hexdigest()!=metrics["sha256"] or metrics["features"]!=FEATURES
        or metrics["threshold"]!=meta["decision_threshold"]):
        raise RuntimeError("Model file, feature order or threshold differs from Module 15.")
    model = xgb.XGBClassifier()
    model.load_model(bytearray(raw))
    app.state.booster = model.get_booster()
    app.state.meta = meta
    snapshots = query("""SELECT DISTINCT a.statistics_snapshot FROM public.risk_assessments a
       JOIN public.fraud_predictions p USING(prediction_id)
       WHERE p.model_version_id=%s AND a.policy_version=%s""",(meta["model_version_id"],POLICY))
    if len(snapshots)!=1:
        raise RuntimeError("Expected one verified Module 17 snapshot.")
    app.state.snapshot = snapshots[0]["statistics_snapshot"]
    yield


app = FastAPI(title="IntelliRisk",version="0.1.0",lifespan=startup,
    description="Local PaySim analysis. Historical labels are for evaluation. Scores are uncalibrated.")


@app.exception_handler(psycopg.Error)
async def unavailable(request,exc):
    logging.error("Database error %s",exc.sqlstate)
    return JSONResponse(status_code=503,content={"detail":"Database query unavailable"})


def mid():
    return app.state.meta["model_version_id"]


@app.get("/health")
def health():
    single("SELECT 1")
    return {"status":"ok","database":"connected","model":app.state.meta["version"]}


@app.get("/summary")
def summary():
    return single("""SELECT count(*) AS scored,
        count(*) FILTER(WHERE p.predicted_is_fraud) AS flagged,
        count(*) FILTER(WHERE p.predicted_is_fraud AND t.actual_is_fraud) AS detected,
        count(*) FILTER(WHERE p.predicted_is_fraud AND NOT t.actual_is_fraud) AS false_alarms,
        count(*) FILTER(WHERE NOT p.predicted_is_fraud AND t.actual_is_fraud) AS missed
        FROM public.fraud_predictions p JOIN public.transactions t USING(transaction_id)
        WHERE p.model_version_id=%s AND t.dataset_key=%s""",(mid(),KEY))


@app.get("/model")
def model_info():
    return app.state.meta


@app.get("/statistics")
def statistics():
    return query("""SELECT analysis_name,sample_size,generated_at FROM public.statistical_results
        WHERE scope_type='sample_snapshot' AND scope_value=%s ORDER BY analysis_name""",
        (app.state.snapshot,))


@app.get("/statistics/{name}")
def statistic(name:str):
    return single("""SELECT analysis_name,sample_size,result_payload FROM public.statistical_results
        WHERE scope_type='sample_snapshot' AND scope_value=%s AND analysis_name=%s""",
        (app.state.snapshot,name))


LIST = """SELECT t.transaction_id,t.step,tt.type_name,t.amount,t.origin_account_id,
 t.destination_account_id,t.actual_is_fraud,p.fraud_probability AS score,
 p.predicted_is_fraud AS flagged,p.threshold_used FROM public.transactions t
 JOIN public.transaction_types tt USING(transaction_type_id)
 LEFT JOIN public.fraud_predictions p ON p.transaction_id=t.transaction_id AND p.model_version_id=%s
 """


@app.get("/transactions")
def transactions(limit:int=Query(20,ge=1,le=100),offset:int=Query(0,ge=0,le=100000)):
    """Unscored sample rows have a null score and flag."""
    return query(LIST+"""WHERE t.dataset_key=%s ORDER BY t.step DESC,t.transaction_id DESC
                        LIMIT %s OFFSET %s""",(mid(),KEY,limit,offset))


@app.get("/alerts")
def alerts(limit:int=Query(50,ge=1,le=100),offset:int=Query(0,ge=0,le=100000)):
    """Historical model flags only. No live notifications or changes to alert status."""
    return query(LIST+"""WHERE t.dataset_key=%s AND p.predicted_is_fraud
        ORDER BY p.fraud_probability DESC,t.transaction_id LIMIT %s OFFSET %s""",(mid(),KEY,limit,offset))


@app.get("/transactions/{transaction_id}")
def transaction(transaction_id:int):
    row = single(LIST+"WHERE t.dataset_key=%s AND t.transaction_id=%s",(mid(),KEY,transaction_id))
    row["explanation"] = None
    if row["score"] is not None:
        row["explanation"] = single("""SELECT a.evidence FROM public.risk_assessments a
           JOIN public.fraud_predictions p USING(prediction_id)
           WHERE p.transaction_id=%s AND p.model_version_id=%s AND a.policy_version=%s
           AND a.statistics_snapshot=%s""",(transaction_id,mid(),POLICY,app.state.snapshot))["evidence"]
    return row


@app.get("/accounts/{account_id}")
def account(account_id:int):
    return single("""SELECT %s::bigint AS account_id,count(*) AS sample_transactions,
      count(*) FILTER(WHERE t.origin_account_id=%s) AS sent,
      count(*) FILTER(WHERE t.destination_account_id=%s) AS received,
      count(p.prediction_id) AS scored,count(*) FILTER(WHERE p.predicted_is_fraud) AS flagged
      FROM public.transactions t LEFT JOIN public.fraud_predictions p
      ON t.transaction_id=p.transaction_id AND p.model_version_id=%s
      WHERE t.dataset_key=%s AND (t.origin_account_id=%s OR t.destination_account_id=%s)
      HAVING count(*)>0""",(account_id,account_id,account_id,mid(),KEY,account_id,account_id))


class Payment(BaseModel):
    model_config = ConfigDict(extra="forbid",json_schema_extra={"example":{
        "type_name":"CASH_OUT","amount":2331777.94,"origin_balance_before":2331777.94}})
    type_name: Literal["PAYMENT","TRANSFER","CASH_IN","CASH_OUT","DEBIT"]
    amount: Decimal = Field(ge=0,max_digits=18,decimal_places=2)
    origin_balance_before: Decimal = Field(ge=0,max_digits=18,decimal_places=2)


def score(row):
    a,b = row.amount,row.origin_balance_before
    values = [np.log1p(float(a)),*(int(row.type_name==t) for t in FEATURES[1:5]),
              np.log1p(float(b)),int(b==0),int(a>b)]
    matrix = xgb.DMatrix(np.array([values],dtype=np.float32),nthread=1)
    model = app.state.booster
    value = float(model.predict(matrix)[0])
    parts = model.predict(matrix,pred_contribs=True)[0]
    cutoff = app.state.meta["decision_threshold"]
    return dict(score=value,threshold=cutoff,flagged=value>=cutoff,
                base_margin=float(parts[-1]),shap_log_odds=dict(zip(FEATURES,map(float,parts[:-1]))),
                model_version=app.state.meta["version"])


@app.post("/predict")
def predict(payment:Payment):
    """Score a hypothetical request. No records are inserted or modified."""
    return score(payment)


def check():
    from fastapi.testclient import TestClient
    with TestClient(app) as client:
        def get(path):
            r=client.get(path)
            r.raise_for_status()
            return r.json()
        print(get("/health"))
        counts=get("/summary")
        print(counts)
        assert counts==dict(scored=2541,flagged=45,detected=30,false_alarms=15,missed=3)
        assert len(get("/alerts"))==45 and len(get("/statistics"))==7
        assert get("/statistics/phase2_03")["result_payload"]
        assert get("/model")["metrics"]["test"]["rows"]==2541
        assert get("/transactions?limit=1")
        row=get("/transactions/12411")
        assert row["explanation"] and get(f"/accounts/{row['origin_account_id']}")
        balance=single("SELECT origin_balance_before FROM public.transactions WHERE transaction_id=12411")
        payload={"type_name":row["type_name"],"amount":str(row["amount"]),
                 "origin_balance_before":str(balance["origin_balance_before"])}
        r=client.post("/predict",json=payload)
        r.raise_for_status()
        result=r.json()
        assert abs(result["score"]-row["score"])<1e-6 and result["flagged"]==row["flagged"]
        assert client.post("/predict",json={**payload,"amount":-1}).status_code==422
        assert client.get("/transactions/0").status_code==404
        print("PASS: ten routes, saved score replay for #12411, invalid input and missing record.")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    password=getpass.getpass("IntelliRisk database password: ")
    if args.check:
        check()
    else:
        uvicorn.run(app,host="127.0.0.1",port=8000)
