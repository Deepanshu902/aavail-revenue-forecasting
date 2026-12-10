import unittest,tempfile,json
from pathlib import Path
from model import *
from app import service,log_event,create_app
import importlib.util
class Core(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory(); cls.root=Path(cls.tmp.name)
        cls.data=pd.DataFrame({'date':pd.date_range('2020-01-01',periods=240),'country':'UK','revenue':np.arange(240)+10,'views':100,'purchases':20})
        cls.models=train(cls.data,cls.root/'models.joblib'); cls.data.to_csv(cls.root/'daily_train.csv',index=False)
    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()
    def test_model(self):
        self.assertGreater(predict(self.data,joblib.load(self.root/'models.joblib'),'all','2020-08-01')['prediction'],0)
    def test_country(self): self.assertEqual(predict(self.data,self.models,'UK','2020-08-01')['country'],'UK')
    def test_invalid(self):
        with self.assertRaises(ValueError): predict(self.data,self.models,'bad','2020-08-01')
    def test_logging(self):
        p=self.root/'test.jsonl'; service(self.data,self.models,p,'all','2020-08-01'); self.assertIn('timestamp',json.loads(p.read_text()))
    @unittest.skipUnless(importlib.util.find_spec('flask'),'Flask not installed')
    def test_api(self):
        c=create_app(self.root).test_client()
        for country in ['all','UK']: self.assertEqual(c.post('/predict',json={'country':country,'date':'2020-08-01'}).status_code,200)
        self.assertEqual(c.post('/predict',json={}).status_code,400); self.assertEqual(c.get('/logfile').status_code,200)
