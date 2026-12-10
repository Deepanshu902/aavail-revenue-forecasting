import zipfile,json
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestRegressor,GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error
ROOT=Path(__file__).parent

def ingest(split='train',archive=ROOT/'data/official.zip'):
    frames=[]
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if f'/cs-{split}/' not in name or not name.endswith('.json'): continue
            d=pd.DataFrame(json.loads(z.read(name)))
            d=d.rename(columns={'total_price':'price','TimesViewed':'times_viewed','StreamID':'stream_id'})
            d['date']=pd.to_datetime(d[['year','month','day']].astype(int))
            d['price']=pd.to_numeric(d['price'],errors='coerce').fillna(0)
            d['times_viewed']=pd.to_numeric(d['times_viewed'],errors='coerce').fillna(0)
            frames.append(d.groupby(['country','date']).agg(revenue=('price','sum'),views=('times_viewed','sum'),purchases=('price','size')).reset_index())
    return pd.concat(frames).groupby(['country','date'],as_index=False).sum()

def daily(data,country):
    d=data if country=='all' else data[data.country==country]
    return d.groupby('date')[['revenue','views','purchases']].sum().reindex(pd.date_range(data.date.min(),data.date.max()),fill_value=0)

def features(d):
    x=pd.DataFrame(index=d.index)
    for col in d:
        for w in (7,30,90): x[f'{col}_{w}']=d[col].shift(1).rolling(w).sum()
    x['month']=x.index.month
    return x

def target(d): return d.revenue.rolling(30).sum().shift(-29)

def train(data,path=ROOT/'models.joblib',report=None):
    models={}; rows=[]
    for c in ['all']+sorted(data.country.unique()):
        d=daily(data,c); x=features(d); y=target(d); valid=x.notna().all(axis=1)&y.notna(); x=x[valid]; y=y[valid]
        cut=int(len(x)*.8); a=x.iloc[:cut-29]; b=x.iloc[cut:]; ya=y.loc[a.index]; yb=y.loc[b.index]
        candidates={'random_forest':RandomForestRegressor(n_estimators=20,max_depth=6,random_state=42),'gradient_boosting':GradientBoostingRegressor(n_estimators=30,max_depth=2,random_state=42)}
        scores={}
        for name,m in [('baseline',None),*candidates.items()]:
            pred=b.revenue_30 if m is None else m.fit(a,ya).predict(b)
            rmse=float(np.sqrt(mean_squared_error(yb,pred))); scores[name]=rmse
            rows.append(dict(country=c,model=name,rmse=rmse,mae=float(mean_absolute_error(yb,pred))))
        best=min(scores,key=scores.get); m=candidates.get(best)
        if m is not None: m.fit(x,y)
        models[c]={'model':m,'name':best,'mean':float(x.revenue_30.mean()),'std':float(x.revenue_30.std()),'rmse':scores[best]}
    joblib.dump(models,path)
    if report: pd.DataFrame(rows).to_csv(report,index=False)
    return models

def predict(data,models,country,date):
    if country not in models: raise ValueError('Unknown country')
    t=pd.Timestamp(date); d=daily(data,country)
    if t<d.index.min()+pd.Timedelta(days=90) or t>d.index.max()+pd.Timedelta(days=1): raise ValueError('Date outside available history')
    d=d.reindex(d.index.union(pd.DatetimeIndex([t])),fill_value=0).sort_index(); x=features(d).loc[[t]]; m=models[country]; recent=float(x.revenue_30.iloc[0]); value=recent if m['model'] is None else float(m['model'].predict(x)[0]); drift=abs(recent-m['mean'])>3*max(m['std'],1)
    return {'country':country,'date':str(t.date()),'prediction':max(0,value),'model':m['name'],'drift':bool(drift)}
