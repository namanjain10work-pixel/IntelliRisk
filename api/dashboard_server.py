"""Launch the local IntelliRisk dashboard using the existing api/main.py."""
import getpass
from pathlib import Path

from fastapi.responses import FileResponse, Response
import uvicorn
if __package__:
    from . import main
else:
    import main

app = main.app
INDEX = Path(__file__).resolve().parents[1]/"dashboard"/"index.html"


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(INDEX, headers={"Cache-Control":"no-store"})


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect width="32" height="32" rx="9" fill="#5143df"/><path d="M7 22V14M15 22V7M23 22V11" stroke="white" stroke-width="4"/></svg>',media_type="image/svg+xml")


@app.get("/monitor", tags=["Dashboard"])
def monitor():
    """Frozen scored period only. No account identities or model inputs."""
    return main.query("""SELECT t.transaction_id AS id,t.step,tt.type_name AS kind,t.amount,
        t.actual_is_fraud AS actual,p.fraud_probability AS score,p.predicted_is_fraud AS flag
        FROM public.fraud_predictions p JOIN public.transactions t USING(transaction_id)
        JOIN public.transaction_types tt USING(transaction_type_id)
        WHERE p.model_version_id=%s AND t.dataset_key=%s
        ORDER BY p.fraud_probability DESC,t.transaction_id""",(main.mid(),main.KEY))


if __name__=="__main__":
    main.password=getpass.getpass("IntelliRisk database password: ")
    uvicorn.run(app,host="127.0.0.1",port=8000)
