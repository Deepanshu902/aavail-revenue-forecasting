from model import *
from datetime import datetime,timezone
import time

def log_event(path,event):
    with open(path,'a') as f: f.write(json.dumps({'timestamp':datetime.now(timezone.utc).isoformat(),**event})+'\n')

def service(data,models,path,country,date):
    start=time.monotonic(); result=predict(data,models,country,date)
    log_event(path,{**result,'runtime_ms':(time.monotonic()-start)*1000}); return result

def create_app(root=ROOT):
    from flask import Flask,request,jsonify
    app=Flask(__name__); root=Path(root)
    def load(): return pd.read_csv(root/'daily_train.csv',parse_dates=['date'])
    @app.post('/predict')
    def forecast():
        try:
            body=request.get_json(); data=load(); models=joblib.load(root/'models.joblib')
            return jsonify(service(data,models,root/'predictions.jsonl',body['country'],body['date']))
        except (ValueError,KeyError,TypeError) as e: return jsonify(error=str(e)),400
    @app.post('/train')
    def retrain():
        train(load(),root/'models.joblib'); return jsonify(status='trained')
    @app.get('/logfile')
    def logfile():
        p=root/'predictions.jsonl'; return jsonify([json.loads(s) for s in p.read_text().splitlines()] if p.exists() else [])
    return app
if __name__=='__main__': create_app().run(host='0.0.0.0',port=8080)
