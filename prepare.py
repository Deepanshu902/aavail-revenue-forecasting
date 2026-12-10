from model import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
if __name__=='__main__':
    data=ingest(); data.to_csv(ROOT/'daily_train.csv',index=False)
    production=ingest('production'); production.to_csv(ROOT/'daily_production.csv',index=False)
    train(data,report=ROOT/'reports/metrics.csv')
    daily(data,'all').revenue.rolling(30).sum().plot(title='Trailing 30-day revenue'); plt.tight_layout(); plt.savefig(ROOT/'reports/revenue.png'); plt.close()
    data.groupby('country').revenue.sum().nlargest(10).plot.bar(title='Top countries by revenue'); plt.tight_layout(); plt.savefig(ROOT/'reports/countries.png'); plt.close()
    pd.read_csv(ROOT/'reports/metrics.csv').query("country == 'all'").set_index('model').rmse.plot.bar(title='Holdout RMSE: baseline vs models'); plt.tight_layout(); plt.savefig(ROOT/'reports/comparison.png'); plt.close()
