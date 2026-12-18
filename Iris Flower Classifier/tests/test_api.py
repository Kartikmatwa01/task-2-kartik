import unittest
from fastapi.testclient import TestClient
from main import app

class IrisApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context=TestClient(app)
        cls.client=cls.context.__enter__()
    @classmethod
    def tearDownClass(cls):
        cls.context.__exit__(None,None,None)
    def test_homepage_serves_interface(self):
        r=self.client.get("/")
        self.assertEqual(r.status_code,200)
        self.assertIn("Iris",r.text)
    def test_health_reports_loaded_model(self):
        r=self.client.get("/health")
        self.assertEqual(r.status_code,200)
        self.assertTrue(r.json()["model_loaded"])
    def test_valid_prediction(self):
        r=self.client.post("/predict",json={"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2})
        self.assertEqual(r.status_code,200)
        self.assertEqual(r.json()["predicted_species"],"setosa")
        self.assertAlmostEqual(sum(r.json()["all_probabilities"].values()),1.0,places=3)
    def test_zero_measurement_rejected(self):
        r=self.client.post("/predict",json={"sepal_length":0,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2})
        self.assertEqual(r.status_code,422)
    def test_nan_rejected(self):
        r=self.client.post("/predict",json={"sepal_length":float("nan"),"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2})
        self.assertEqual(r.status_code,422)
    def test_unknown_fields_rejected(self):
        r=self.client.post("/predict",json={"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2,"extra":1})
        self.assertEqual(r.status_code,422)

if __name__=="__main__":
    unittest.main()
