"""IntelliRisk historical review. Run from the repo root. No model retraining.
Default reads PostgreSQL only. --refresh rechecks Modules 16/17 and saves missing
assessments. --every-hours repeats while this process remains running.
"""
import argparse
import getpass
import importlib
import os
import time
from datetime import datetime, timezone
from html import escape
from pathlib import Path

import psycopg
from psycopg.rows import dict_row

assessment = importlib.import_module("17_assess")
VERSION = "paysim-100k-v1"
REPORT = Path("r/reports/18_investigations.html")


def read(db, snapshot=None):
    db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
    params = ("intellirisk_xgb", VERSION, assessment.POLICY)
    if snapshot is None:
        choices = db.execute("""SELECT DISTINCT a.statistics_snapshot
            FROM public.risk_assessments a JOIN public.fraud_predictions p USING(prediction_id)
            JOIN public.model_versions m USING(model_version_id)
            WHERE m.model_name=%s AND m.version=%s AND a.policy_version=%s""",params).fetchall()
        if len(choices)!=1:
            raise ValueError("Expected one snapshot. Use --refresh to select the verified snapshot.")
        snapshot = choices[0][0]
    with db.cursor(row_factory=dict_row) as cur:
        cur.execute("""SELECT p.transaction_id AS id, t.step, tt.type_name AS kind, t.amount,
            t.origin_balance_before AS balance, t.actual_is_fraud AS actual,
            p.fraud_probability AS score, p.threshold_used AS cutoff,
            p.predicted_is_fraud AS flag, a.evidence AS evidence
            FROM public.model_versions m JOIN public.fraud_predictions p USING(model_version_id)
            JOIN public.transactions t USING(transaction_id)
            JOIN public.transaction_types tt USING(transaction_type_id)
            LEFT JOIN public.risk_assessments a ON p.prediction_id=a.prediction_id
            AND a.policy_version=%s AND a.statistics_snapshot=%s
            WHERE m.model_name=%s AND m.version=%s
            ORDER BY p.fraud_probability DESC, p.transaction_id""",
            (assessment.POLICY,snapshot,*params[:2]))
        rows = cur.fetchall()
    if len(rows)!=2541 or len({r["id"] for r in rows})!=len(rows):
        raise ValueError("Unexpected PaySim v1 prediction count or duplicate transaction.")
    for r in rows:
        if (not r["evidence"] or r["evidence"]["type_name"]!=r["kind"]
                or r["actual"] is None or r["flag"]!=(r["score"]>=r["cutoff"])):
            raise ValueError(f"Inconsistent assessment for transaction {r['id']}")
    return rows,snapshot


def case(r):
    e = r["evidence"]
    balance = r["balance"]
    factors = []
    for name in e["strongest_features"]:
        if name in {"CASH_IN","DEBIT","PAYMENT","TRANSFER"}:
            label = name+" indicator = "+str(int(r["kind"]==name))
        elif name=="amount_exceeds_balance":
            label = "Amount exceeds starting balance = "+str(r["amount"]>balance)
        elif name=="zero_balance":
            label = "Zero starting balance = "+str(balance==0)
        else:
            label = {"log1p_amount":"Log amount","log1p_origin_balance":"Log starting balance"}.get(name,name)
        v = e["shap_log_odds"][name]
        direction = "raised" if v>0 else "lowered" if v<0 else "did not change"
        factors.append(f"<li>{escape(label)} {direction} the model margin ({v:+.4f})</li>")
    status = ("Detected fraud" if r["actual"] else "False alarm") if r["flag"] else "Missed fraud"
    return f"""<details><summary>#{r['id']} · {escape(r['kind'])} · {r['amount']:,.2f}
    <b>{status}</b> · score {r['score']:.6f}</summary>
    <p>Step {r['step']} · Starting balance {balance:,.2f} · Cutoff {r['cutoff']:.8f}</p>
    <ul>{''.join(factors)}</ul><p>Historical fraud rate for this type across the full sample
    {e['retrospective_type_fraud_pct']:.4f}% (context only).</p></details>"""


def render(rows,snapshot):
    flags = [r for r in rows if r["flag"]]
    missed = [r for r in rows if r["actual"] and not r["flag"]]
    tp = sum(r["actual"] for r in flags)
    counts = (len(rows),len(flags),tp,len(flags)-tp,len(missed))
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width"><title>IntelliRisk | Historical review</title>
<style>body{{margin:3rem auto;padding:0 5%;max-width:960px;background:#f4f7f9;color:#193448;font:16px/1.6 system-ui}}
h1,h2{{line-height:1.2}}b,h2{{color:#07695d}}details{{background:white;border:1px solid #dce5eb;padding:12px;margin:.45rem 0;border-radius:8px}}
summary{{cursor:pointer}}summary b{{margin-left:1em}}aside{{padding:18px;background:#153a50;color:white}}footer{{overflow-wrap:anywhere;font-size:.85rem}}
</style><body><b>INTELLIRISK / PAYSIM / HISTORICAL REVIEW</b><h1>Investigation report</h1>
<aside>{len(rows):,} scored · {len(flags)} flagged · {tp} detected frauds · {len(flags)-tp} false alarms · {len(missed)} missed frauds</aside>
<p>Expand a transaction for its three largest absolute TreeSHAP contributions in log-odds.
Positive values raise the score relative to the model baseline. An inactive indicator can contribute.
Model scores are uncalibrated. Labels are shown for retrospective evaluation only.</p>
<h2>Missed frauds ({len(missed)})</h2>{''.join(map(case,missed))}
<h2>Flagged transactions ({len(flags)})</h2>{''.join(map(case,flags))}
<footer>{VERSION} · {escape(snapshot)} · {datetime.now(timezone.utc).isoformat()}</footer></body></html>"""
    return html,counts


def run(settings,refresh):
    with psycopg.connect(**settings) as db:
        snapshot = None
        if refresh:
            cases,summary = importlib.import_module("16_explain").load(db)
            db.commit()
            inserted = assessment.publish(db,cases,summary)
            db.commit()
            snapshot = summary["statistics_snapshot"]
            print("New assessments:",inserted)
        rows,snapshot = read(db,snapshot)
    doc,counts = render(rows,snapshot)
    if counts!=(2541,45,30,15,3):
        raise ValueError(f"Counts differ from the frozen evaluation: {counts}")
    REPORT.parent.mkdir(parents=True,exist_ok=True)
    tmp = REPORT.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(doc,encoding="utf-8")
    tmp.replace(REPORT)
    print("Verified 2,541 scores | 45 flags | 30 detected | 15 false alarms | 3 missed")
    print("Saved",REPORT,flush=True)


def test():
    r = dict(id=1,kind="TRANSFER",amount=20,balance=10,step=600,score=.8,cutoff=.1,
             actual=False,flag=True,evidence=dict(strongest_features=["CASH_IN"],
             shap_log_odds={"CASH_IN":-.5},retrospective_type_fraud_pct=.7))
    doc,c = render([r,dict(r,id=2,actual=True,flag=False,score=.01),
                    dict(r,id=3,actual=True),dict(r,id=4,flag=False,score=.01)],"demo")
    assert c==(4,2,1,1,1) and "CASH_IN indicator = 0 lowered" in doc
    assert doc.count("<details>")==3 and "#4 " not in doc
    print("PASS: outcomes, inactive indicator, SHAP direction and review counts.")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--refresh",action="store_true")
    p.add_argument("--batch",action="store_true",help="Use libpq credentials without prompting")
    p.add_argument("--every-hours",type=int,help="Repeat until Ctrl+C, requires running WSL")
    args = p.parse_args()
    if args.self_test:
        test()
    else:
        if args.every_hours is not None and args.every_hours<1:
            p.error("Specify a positive number of hours.")
        settings = dict(host="localhost",dbname="intellirisk",user="intellirisk_user",connect_timeout=10)
        if not args.batch:
            settings["password"]=getpass.getpass("IntelliRisk database password: ")
        try:
            while True:
                run(settings,args.refresh)
                if not args.every_hours:
                    break
                time.sleep(args.every_hours*3600)
        except KeyboardInterrupt:
            print("Stopped.")
