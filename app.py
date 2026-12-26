import json, sqlite3, csv, io, shutil
from pathlib import Path
import numpy as np, joblib
from fastapi import FastAPI, UploadFile, HTTPException
from fastapi.responses import FileResponse, Response
import ml

ROOT = Path(__file__).parent; STORE = ROOT/"data"; STORE.mkdir(exist_ok=True)
app = FastAPI(title="Breast cancer optimization study")

def db():
    c = sqlite3.connect(STORE/"app.db")
    c.execute("create table if not exists results(id integer primary key, body text)")
    c.execute("create table if not exists predictions(id integer primary key, at text default current_timestamp, inputs text, label text, probability real)")
    return c

def results():
    c = db(); r = c.execute("select body from results where id=1").fetchone(); c.close()
    if not r: raise HTTPException(404,"Upload the dataset first.")
    return json.loads(r[0])

@app.get("/")
def home(): return FileResponse(ROOT/"static/index.html")

@app.post("/api/train")
def train(file: UploadFile):
    ext = Path(file.filename).suffix.lower()
    if ext not in (".csv",".xlsx"): raise HTTPException(400,"Choose a .csv or .xlsx file.")
    path = STORE/f"upload{ext}"
    with path.open("wb") as f: shutil.copyfileobj(file.file,f)
    try:
        X,y,maps = ml.load(path)
        paper,_ = ml.run(X,y,False); fixed,best = ml.run(X,y,True)
    except ValueError as e: raise HTTPException(400,str(e))
    body = {"paper":paper,"corrected":fixed,"maps":maps,
            "points":{"x":X.tolist(),"y":y.tolist()}}
    joblib.dump(dict(best,maps=maps), STORE/"model.joblib")
    c = db()
    with c: c.execute("insert or replace into results values(1,?)",(json.dumps(body),))
    c.close(); return body

@app.get("/api/results")
def get_results(): return results()

@app.post("/api/predict")
def predict(values: dict):
    results(); m = joblib.load(STORE/"model.joblib")
    try:
        row = np.array([m["maps"][f].index(values[f]) if f in m["maps"] else float(values[f]) for f in ml.FEATURES])
    except (KeyError,ValueError): raise HTTPException(400,"Fill in all 8 fields with valid values.")
    z = ((row-m["lo"])/m["span"])[m["mask"]].reshape(1,-1)
    label = "Malignant" if m["model"].predict(z)[0] else "Benign"
    p = float(m["model"].predict_proba(z)[0,1])
    c = db()
    with c: c.execute("insert into predictions(inputs,label,probability) values(?,?,?)",(json.dumps(values),label,p))
    c.close(); return {"label":label,"probability":p}

@app.get("/api/history")
def history():
    c = db(); r = c.execute("select at,label,probability from predictions order by id desc limit 10").fetchall(); c.close()
    return r

@app.get("/api/export.csv")
def export():
    r = results(); s = io.StringIO(); w = csv.writer(s)
    cols = ["accuracy","recall","specificity","precision","f1","rmse","mse","mcc","kappa","auc"]
    w.writerow(["protocol","model",*cols,"tn","fp","fn","tp"])
    for p in ("paper","corrected"):
        for n,v in r[p]["models"].items(): w.writerow([p,n,*[round(v[k],4) for k in cols],*v["cm"]])
    return Response(s.getvalue(), media_type="text/csv", headers={"Content-Disposition":"attachment; filename=results.csv"})
