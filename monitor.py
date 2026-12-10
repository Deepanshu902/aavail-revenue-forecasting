from model import *
if __name__=='__main__':
    a=pd.read_csv(ROOT/'daily_train.csv',parse_dates=['date']); b=pd.read_csv(ROOT/'daily_production.csv',parse_dates=['date']); d=pd.concat([a,b]); models=joblib.load(ROOT/'models.joblib'); rows=[]
    for c in ['all','United Kingdom']:
        actual=target(daily(d,c)).dropna()
        for t in pd.date_range(b.date.min(),b.date.max()-pd.Timedelta(days=29),freq='7D'):
            p=predict(d,models,c,t); p['actual']=float(actual.loc[t]); p['absolute_error']=abs(p['actual']-p['prediction']); rows.append(p)
    pd.DataFrame(rows).to_csv(ROOT/'reports/production_monitor.csv',index=False)
