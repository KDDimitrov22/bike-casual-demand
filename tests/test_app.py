import unittest
from unittest.mock import patch
import numpy as np
import routes
from app import app

PAYLOAD = {'date': '2012-11-10', 'temp': 18, 'hum': 55, 'windspeed': 10, 'weathersit': 2, 'holiday': False}

class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_health_and_direct_inference(self):
        health = self.client.get('/api/health').get_json()
        self.assertTrue(health['model_loaded'])
        self.assertTrue(health['preprocessing_loaded'])
        result = self.client.post('/api/predict', json=PAYLOAD).get_json()
        self.assertEqual(result['source'], 'mlp_model')
        cal = routes._parse_calendar(PAYLOAD['date'], False)
        prep = routes._ARTIFACTS['prep']
        t, h, w, _ = routes._validate_and_normalize(18, 55, 10, 2, prep)
        x = routes._build_batch_matrix(cal, t, h, w, 2, prep)
        direct = routes._ARTIFACTS['model'](x, training=False).numpy().reshape(-1)
        expected = [round(float(v)) for v in np.maximum(0, np.expm1(np.maximum(direct, 0)))]
        self.assertEqual(result['hourly'], expected)
        self.assertEqual(result['total'], sum(expected))
        self.assertEqual(result['peak_hour'], int(np.argmax(expected)))
        self.assertEqual(cal['workingday'], 0)

    def test_calendar_and_bad_weather(self):
        self.assertEqual(routes._parse_calendar('2012-07-04', True)['workingday'], 0)
        for change in ({'holiday': None}, {'weathersit': 0}, {'weathersit': 1.5}):
            self.assertEqual(self.client.post('/api/predict', json={**PAYLOAD, **change}).status_code, 400)

    def test_unavailable_fallback_is_identified(self):
        with patch.dict(routes._ARTIFACTS, {'model': None, 'model_loaded': False}):
            self.assertFalse(self.client.get('/api/health').get_json()['model_loaded'])
            self.assertEqual(self.client.post('/api/predict', json=PAYLOAD).get_json()['source'], 'fallback_heuristic')

    def test_ui_connection_contract(self):
        from pathlib import Path
        js = Path('static/script.js').read_text(encoding='utf-8')
        html = self.client.get('/').get_data(as_text=True)
        self.assertIn('id="status"', html)
        self.assertNotIn('????????', html)
        self.assertNotIn('????????', js)
        self.assertIn('weathersit: state.s + 1', js)
        self.assertIn("result.source !== 'mlp_model'", js)
        self.assertIn('const hourly = result.hourly', js)
        self.assertIn('const totalRides = result.total', js)
        self.assertIn('const peakHour = result.peak_hour', js)
        self.assertNotIn('function predict(', js)

if __name__ == '__main__': unittest.main()

