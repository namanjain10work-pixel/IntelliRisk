"""Launch the local demo from the repository root with python3 docker/start.py."""
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
COMPOSE = ["docker","compose","-f",str(HERE/"compose.yaml")]
PSQL = ["exec","-T","db","psql","-X","-v","ON_ERROR_STOP=1","-U","postgres","-d","intellirisk"]
EXPECTED = {"scored":2541,"flagged":45,"detected":30,"false_alarms":15,"missed":3}


def run(*args, **kw):
    return subprocess.run(args,cwd=ROOT,check=True,**kw)


def envfile(name,key):
    path = HERE/name
    if not path.exists():
        with path.open("x") as f:
            f.write(key+"="+secrets.token_hex(32)+"\n")
    if path.is_symlink():
        raise SystemExit("Refusing a symlinked environment file.")
    text = path.read_text().strip()
    if not re.fullmatch(key+"=[a-f0-9]{64}",text):
        raise SystemExit(f"Unexpected format in {name}. Existing credentials preserved.")
    return text.split("=")[1]


def query(sql):
    return run(*COMPOSE,*PSQL,"-At","-c",sql,stdout=subprocess.PIPE,text=True).stdout.strip()


def bootstrap(pw):
    state = query("SELECT count(*) FROM pg_tables WHERE schemaname='public'")
    if state=="0":
        if not shutil.which("pg_dump"):
            raise SystemExit("pg_dump is missing in WSL. Install the PostgreSQL client.")
        print("Copying the WSL intellirisk database. Enter its existing PostgreSQL password.",flush=True)
        # Finish the export before opening the restore transaction.
        with tempfile.TemporaryFile() as batch:
            run("pg_dump","-h","localhost","-p","5432","-U","intellirisk_user",
                "-d","intellirisk","--no-owner","--no-privileges","--format=plain",stdout=batch)
            batch.seek(0)
            run(*COMPOSE,*PSQL,"--single-transaction","-q","-f","-",stdin=batch)
    else:
        print("Reusing Docker snapshot. No WSL data will be imported.")
    count = query("SELECT count(*) FROM public.risk_assessments")
    if int(count)<2541:
        raise SystemExit("Incomplete snapshot. No data removed.")
    sql = """BEGIN;
    SELECT 'CREATE ROLE risk_reader LOGIN' WHERE NOT EXISTS
        (SELECT 1 FROM pg_roles WHERE rolname='risk_reader') \\gexec
    ALTER ROLE risk_reader LOGIN PASSWORD '%s';
    GRANT CONNECT ON DATABASE intellirisk TO risk_reader;
    GRANT USAGE ON SCHEMA public TO risk_reader;
    GRANT SELECT ON public.transactions,public.transaction_types,public.fraud_predictions,
      public.model_versions,public.risk_assessments,public.statistical_results TO risk_reader;
    COMMIT;
    """ % pw
    run(*COMPOSE,*PSQL,"-q","-f","-",input=sql,text=True)


def check():
    def get(route):
        with urlopen("http://127.0.0.1:8080/"+route,timeout=15) as response:
            return response.read()
    summary=json.loads(get("summary"))
    if summary!=EXPECTED or len(json.loads(get("monitor")))!=2541 or b"IntelliRisk" not in get(""):
        raise SystemExit("Dashboard verification failed. Review docker compose logs.")
    print("PASS: Docker dashboard, model and database",summary)
    print("Open http://127.0.0.1:8080/")


def main():
    os.umask(0o077)
    for file in ("api/main.py","api/dashboard_server.py","dashboard/index.html",
                 "data/processed/15_xgb_v1.ubj"):
        if not (ROOT/file).is_file():
            raise SystemExit("Missing "+file+". Keep docker/ inside IntelliRisk.")
    run("docker","info",stdout=subprocess.DEVNULL)
    envfile(".env.db","POSTGRES_PASSWORD")
    pw=envfile(".env.app","PGPASSWORD")
    run(*COMPOSE,"config","--quiet")
    run(*COMPOSE,"build","app")
    run(*COMPOSE,"up","-d","--wait","db")
    bootstrap(pw)
    run(*COMPOSE,"up","-d","--wait","app")
    check()


if __name__=="__main__":
    try:
        main()
    except (subprocess.CalledProcessError,OSError) as exc:
        print("Setup stopped:",exc,file=sys.stderr)
        sys.exit(1)
