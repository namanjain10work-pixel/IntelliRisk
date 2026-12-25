"""IntelliRisk sample loader. Run from the repository root with Python 3.10+."""
import argparse
import csv
import getpass
import io
import random
import zipfile
from contextlib import ExitStack
from decimal import Decimal
from pathlib import Path

import psycopg

HEADER = "step type amount nameOrig oldbalanceOrg newbalanceOrig nameDest oldbalanceDest newbalanceDest isFraud isFlaggedFraud".lower().split()
KEY = "ealaxi/paysim1-v1"  # Keep the same key and row order for the full import.


def sample(path, size):
    # Reservoir sampling gives each record equal chance without loading the full file.
    rng = random.Random(42)
    rows = []
    with ExitStack() as stack:
        if zipfile.is_zipfile(path):
            archive = stack.enter_context(zipfile.ZipFile(path))
            names = [n for n in archive.namelist() if n.lower().endswith('.csv') and not n.startswith('__MACOSX/')]
            if len(names) != 1:
                raise ValueError("Expected one CSV inside the ZIP")
            stream = stack.enter_context(archive.open(names[0]))
        else:
            stream = stack.enter_context(path.open('rb'))
        reader = csv.reader(io.TextIOWrapper(stream, encoding='utf-8-sig', newline=''), strict=True)
        if [s.strip().lower() for s in next(reader, [])] != HEADER:
            raise ValueError("Unexpected PaySim header. Use the original unmodified CSV or ZIP.")
        for i, row in enumerate(reader, 1):
            if len(row) != 11:
                raise ValueError(f"Wrong field count at record {i}")
            if i <= size:
                rows.append((i, row))
            else:
                j = rng.randrange(i)
                if j < size:
                    rows[j] = (i, row)
            if i % 1000000 == 0:
                print(f"Scanned {i:,} records", flush=True)
    if len(rows) < size:
        raise ValueError(f"Only {len(rows)} records available")
    print(f"Source records: {i:,} | Sample: {size:,} | Seed: 42")
    return sorted(rows)


def validate(i, row):
    step, kind, amount, src, a, b, dst, c, d, fraud, flagged = map(str.strip, row)
    if not src or not dst or int(step) < 1 or kind not in {'PAYMENT','TRANSFER','CASH_OUT','CASH_IN','DEBIT'}:
        raise ValueError(f"Invalid transaction at record {i}")
    if fraud not in ('0','1') or flagged not in ('0','1'):
        raise ValueError(f"Invalid label at record {i}")
    money = [Decimal(x) for x in (amount, a, b, c, d)]
    if any(not x.is_finite() or x != x.quantize(Decimal('0.01')) for x in money) or money[0] < 0:
        raise ValueError(f"Invalid amount or balance at record {i}")
    return (i, int(step), kind, money[0], src, dst, *money[1:], fraud == '1', flagged == '1')


def load(conn, rows):
    with conn.cursor() as cur:
        cur.execute("""CREATE TEMP TABLE stage (
            n bigint PRIMARY KEY, step int, kind text, amount numeric,
            src text, dst text, a numeric, b numeric, c numeric, d numeric,
            fraud boolean, flagged boolean) ON COMMIT DROP""")
        with cur.copy("COPY stage FROM STDIN") as copy:
            for i, row in rows:
                copy.write_row(validate(i, row))
        cur.execute("ANALYZE stage")
        cur.execute("""INSERT INTO accounts(external_account_id)
            SELECT id FROM (SELECT src AS id FROM stage UNION SELECT dst FROM stage) ids
            ON CONFLICT (external_account_id) DO NOTHING""")
        accounts = cur.rowcount
        cur.execute("""INSERT INTO transactions (
            dataset_key,source_row,step,transaction_type_id,amount,
            origin_account_id,destination_account_id,origin_balance_before,
            origin_balance_after,destination_balance_before,destination_balance_after,
            actual_is_fraud,source_flagged_fraud)
            SELECT %s,s.n,s.step,t.transaction_type_id,s.amount,
                   x.account_id,y.account_id,s.a,s.b,s.c,s.d,s.fraud,s.flagged
            FROM stage s
            JOIN accounts x ON x.external_account_id=s.src
            JOIN accounts y ON y.external_account_id=s.dst
            JOIN transaction_types t ON t.type_name=s.kind
            ON CONFLICT (dataset_key,source_row) DO NOTHING""", (KEY,))
        added = cur.rowcount
        cur.execute("""SELECT count(*),count(*) FILTER (WHERE actual_is_fraud)
            FROM transactions t JOIN stage s ON t.source_row=s.n
            WHERE dataset_key=%s""", (KEY,))
        total, fraud = cur.fetchone()
        if total != len(rows):
            raise ValueError("Missing transaction type or account. Import cancelled.")
        return accounts, added, total, fraud


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file', type=Path)
    parser.add_argument('--size', type=int, default=100000)
    args = parser.parse_args()
    if not 1 <= args.size <= 100000:
        parser.error("Sample size must be between 1 and 100000")
    records = sample(args.file, args.size)
    with psycopg.connect(host='localhost', dbname='intellirisk', user='intellirisk_user',
                         password=getpass.getpass('IntelliRisk database password: ')) as db:
        accounts, added, total, fraud = load(db, records)
    print(f"New accounts: {accounts:,} | New transactions: {added:,}")
    print(f"Verified sample: {total:,} | Fraud labels: {fraud:,} ({fraud/total:.3%})")
