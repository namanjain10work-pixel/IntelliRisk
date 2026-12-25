"""IntelliRisk Phase 2. Run from the repo root. Default is local report only."""
import argparse
import csv
import getpass
import hashlib
import html
import json
import math
from pathlib import Path

import psycopg

KEY = "ealaxi/paysim1-v1"
FILES = [
    "amount_summary type_summary", "02_cutoffs 02_by_type",
    "03_fraud_rates 03_transfer_vs_cashout",
    "04_association 04_expected_counts 04_amount_test", "05_logistic",
    "06_roles 06_hourly 06_blocks", "07_change_point 07_candidates"
]
NAMES = ["Amounts", "Alert thresholds", "Fraud rates", "Group tests",
         "Logistic regression", "Account roles and time", "Rate change"]


def parse(s):
    if s in ("NA", ""):
        return None
    try:
        value = float(s)
    except ValueError:
        return s
    if not math.isfinite(value):
        raise ValueError("Non-finite number in CSV")
    return int(value) if value.is_integer() else value


def read(name):
    with (Path("data/processed") / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        keys = [k or "row_name" for k in next(reader)]
        rows = [dict(zip(keys, map(parse, row), strict=True)) for row in reader]
    if not rows or len(keys) != len(set(keys)):
        raise ValueError("Empty or malformed file: " + name)
    return rows


def check(condition, detail):
    if not condition:
        raise ValueError("Check failed: " + detail)


def prepare():
    data = {k: read(k) for group in FILES for k in group.split()}
    a = data["amount_summary"][0]
    n = a["n"]
    rates = {r["type_name"]: r for r in data["03_fraud_rates"]}
    f = rates["ALL"]["fraud"]
    check((n, f, rates["ALL"]["n"]) == (100000, 125, 100000), "seed-42 sample counts")
    check(abs(a["total"]-18015223400.58)<0.01, "amount total")
    for k in ("type_summary","04_expected_counts","06_hourly","06_blocks"):
        check((sum(r["n"] for r in data[k]),sum(r["fraud"] for r in data[k]))==(n,f),k)
    for k in ("type_summary","04_expected_counts"):
        for r in data[k]:
            ref = rates[r["type"]]
            check((r["n"],r["fraud"])==(ref["n"],ref["fraud"]), k+" type counts")
    for r in data["02_cutoffs"]:
        check(r["true_pos"]+r["missed"]==f and r["true_pos"]+r["false_pos"]==r["flagged"],"alerts")
    check(sum(r["n"] for r in data["02_by_type"])==n,"category counts")
    check(data["04_association"][0]["n"]==data["04_amount_test"][0]["n"]==n,"test sizes")
    roles = data["06_roles"]
    check(sum(r["one"]+r["repeat_obs"] for r in roles)==192834,"account counts")
    w = data["07_change_point"][0]
    blocks = [r for r in data["06_blocks"] if r["end_step"]-r["start_step"]==23]
    for side, selected in [("before", [r for r in blocks if r["block"]<=w["after_block"]]),
                           ("after", [r for r in blocks if r["block"]>w["after_block"]])]:
        for col in ("n","fraud"):
            check(sum(r[col] for r in selected)==w[side+"_"+col],"time split "+side)
    check(math.isclose(max(r["LR"] for r in data["07_candidates"]),w["LR"]),"best split")
    fit = next(r for r in data["05_logistic"] if r["term"]=="log2_amount" and r["model"]=="adjusted")
    pair = rates["TRANSFER"]["n"] + rates["CASH_OUT"]["n"]
    check(pair==43584,"regression subset")
    sizes = [n,n,n,n,pair,n,w["before_n"]+w["after_n"]]
    # A changed set of results gets a new snapshot. Identical runs reuse it.
    digest = hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
    scope = KEY + ":seed42:" + digest
    rows = []
    for i, group in enumerate(FILES):
        payload = json.dumps({k:data[k] for k in group.split()},allow_nan=False)
        rows.append((f"phase2_{i+1:02d}", "sample_snapshot", scope, sizes[i], payload))
    return data, rows, fit


def report(data, rows, fit):
    a = data["amount_summary"][0]
    w = data["07_change_point"][0]
    g = data["04_association"][0]
    role = data["06_roles"]
    def table(key, fields):
        fields = fields.split()
        def cell(v):
            if v is None:
                return "—"
            if isinstance(v,float):
                return f"{v:,.5g}"
            return html.escape(str(v))
        head = "".join("<th>"+k.replace("_"," ")+"</th>" for k in fields)
        body = "".join("<tr>"+"".join("<td>"+cell(row[k])+"</td>" for k in fields)+"</tr>" for row in data[key])
        return "<div><table><thead><tr>"+head+"</tr></thead><tbody>"+body+"</tbody></table></div>"
    doc = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>IntelliRisk | PaySim sample</title><style>
body{{font:16px/1.55 system-ui;color:#19354b;max-width:940px;margin:4% auto;padding:0 4%}}
h1{{line-height:1.15}} h2{{margin:1.7em 0 .4em;color:#126b69}}div{{overflow:auto}}
table{{width:100%;border-collapse:collapse;font-size:.87rem;font-variant-numeric:tabular-nums}}
td,th{{padding:7px;border-bottom:1px solid #d2dfdf;text-align:right}}td:first-child,th:first-child{{text-align:left}}
th{{background:#e6f3f1}}aside{{padding:16px;background:#e6f3f1}}small{{overflow-wrap:anywhere}}
@media print{{table,aside{{break-inside:avoid}}h2{{break-after:avoid}}}}
</style><body><b>INTELLIRISK / PHASE 2</b><h1>Fraud in the PaySim sample</h1>
<aside>125 of 100,000 simulated transactions carried a fraud label (0.125%). All came from two transaction types.
These are exploratory findings from a random sample with seed 42.</aside>
<h2>01 &nbsp; Transaction amounts</h2>Mean {a['mean']:,.2f} · Median {a['median']:,.2f} · Standard deviation {a['sd']:,.2f}.
The high upper tail pulls the mean above the median.
<h2>02 &nbsp; Alert workload</h2>{table("02_cutoffs","row_name flagged true_pos false_pos missed precision_pct recall_pct")}
<p>Both rules were evaluated on the sample used to set their cutoffs. Neither is a validated classifier.</p>
<h2>03 &nbsp; Fraud rates and 95% Wilson intervals</h2>{table("03_fraud_rates","type_name n fraud rate_pct low95_pct high95_pct")}
<p>TRANSFER versus CASH_OUT rate ratio {data['03_transfer_vs_cashout'][0]['rate_ratio']:.2f}. A zero observed count still allows uncertainty.</p>
<h2>04 &nbsp; Differences between categories</h2>Pearson chi-square {g['chi_squared']:.2f}, simulated p = {g['monte_carlo_p']:.3g},
Cramér’s V = {g['cramer_v']:.3f}. The overall association is small. The amount rank test gave Kruskal–Wallis H = {data['04_amount_test'][0]['H']:.2f}.
<h2>05 &nbsp; Adjusted fraud odds</h2>Among 43,584 transfers and cash-outs, doubling the amount was associated with
{fit['odds_ratio']:.2f} times the odds of fraud holding type fixed (95% interval {fit['low95']:.2f} to {fit['high95']:.2f}).
The type estimate is less precise. This comparison cannot establish causation.
<h2>06 &nbsp; Account history</h2>{sum(r['one'] for r in role):,} accounts appeared once. Sparse sample history limits profiling.
{table("06_roles","role one repeat_obs sent received")}
<h2>07 &nbsp; Candidate change after step {w['after_step']}</h2>
<p>Fraud labels rose from {w['before_fraud']} of {w['before_n']:,} ({w['before_pct']:.3f}%) to {w['after_fraud']} of {w['after_n']:,}
({w['after_pct']:.3f}%). The scan excluded the partial last block. Simulated scan p = {w['scan_p']:.4g}.</p>
<aside>Linked events may violate independence. Check this shift on the full timeline. Keep fraud labels and retrospective summaries out of model inputs.</aside>
<small>Snapshot {rows[0][2]}</small></body></html>"""
    path = Path("r/reports/phase2.html")
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(doc,encoding="utf-8")
    print("Report:",path)


def publish(conn, rows):
    cur = conn.cursor()
    cur.execute("SELECT pg_advisory_xact_lock(752074208)")
    cur.execute("""SELECT count(*),count(*) FILTER (WHERE actual_is_fraud),sum(amount)
                   FROM public.transactions WHERE dataset_key=%s""",(KEY,))
    n,f,total = cur.fetchone()
    check((n,f,str(total))==(100000,125,"18015223400.58"),"live database sample")
    query = """SELECT analysis_name, sample_size, result_payload FROM public.statistical_results
               WHERE scope_type=%s AND scope_value=%s ORDER BY analysis_name"""
    args = rows[0][1:3]
    cur.execute(query,args)
    existing = cur.fetchall()
    if not existing:
        cur.executemany("""INSERT INTO public.statistical_results
            (analysis_name,scope_type,scope_value,sample_size,result_payload)
            VALUES (%s,%s,%s,%s,%s::jsonb)""",rows)
    cur.execute(query,args)
    check(cur.fetchall()==[(r[0],r[3],json.loads(r[4])) for r in rows],"database read-back")
    return "Already saved" if existing else "Inserted"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish",action="store_true",help="Save the verified snapshot in PostgreSQL")
    opts = parser.parse_args()
    data, rows, fit = prepare()
    print("PASS: Phase 2 consistency checks across 15 CSV files.")
    report(data, rows, fit)
    if opts.publish:
        with psycopg.connect(host="localhost",dbname="intellirisk",user="intellirisk_user",
                             password=getpass.getpass("IntelliRisk database password: ")) as conn:
            status = publish(conn,rows)
        print(status + ": 7 verified module results.")
    else:
        print("Local report only. No database changes.")
