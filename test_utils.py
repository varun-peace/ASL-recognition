# ASL Recognition Testing Utilities

import unittest
import numpy as np
import json
import requests
import cv2
from unittest.mock import Mock, patch
import tempfile
import os

class TestASLAPI(unittest.TestCase):
    """Test suite for ASL Recognition API"""

    def setUp(self):
        self.base_url = "http://localhost:8000"
        self.test_landmarks = self.generate_test_landmarks()

    def generate_test_landmarks(self):
        """Generate realistic test hand landmarks"""
        # 21 hand landmarks with x, y, z coordinates
        landmarks = []
        for i in range(21):
            x = 0.5 + np.random.normal(0, 0.1)  # Center around 0.5
            y = 0.5 + np.random.normal(0, 0.1)
            z = np.random.normal(0, 0.01)  # Small depth variation
            landmarks.append([x, y, z])
        return landmarks

    def test_health_check(self):
        """Test API health check endpoint"""
        response = requests.get(f"{self.base_url}/health")
        self.assertEqual(response.status_code, 200)

        data = response.json()
        self.assertIn("status", data)
        self.assertEqual(data["status"], "healthy")

    def test_prediction_endpoint(self):
        """Test prediction endpoint with valid landmarks"""
        payload = {"landmarks": self.test_landmarks}
        response = requests.post(f"{self.base_url}/predict", json=payload)

        self.assertEqual(response.status_code, 200)

        data = response.json()
        self.assertIn("predicted_letter", data)
        self.assertIn("confidence", data)
        self.assertIn("processing_time", data)
        self.assertIsInstance(data["confidence"], float)
        self.assertTrue(0 <= data["confidence"] <= 1)

    def test_invalid_landmarks(self):
        """Test prediction with invalid landmarks"""
        # Too few landmarks
        payload = {"landmarks": [[0.5, 0.5, 0.0]]}
        response = requests.post(f"{self.base_url}/predict", json=payload)
        self.assertEqual(response.status_code, 400)

        # Invalid coordinate format
        payload = {"landmarks": [["invalid", 0.5, 0.0]] * 21}
        response = requests.post(f"{self.base_url}/predict", json=payload)
        self.assertEqual(response.status_code, 422)

    def test_model_info(self):
        """Test model information endpoint"""
        response = requests.get(f"{self.base_url}/model/info")
        self.assertEqual(response.status_code, 200)

        data = response.json()
        self.assertIn("name", data)
        self.assertIn("version", data)
        self.assertIn("classes", data)
        self.assertEqual(len(data["classes"]), 26)  # A-Z letters

class TestDataCollection(unittest.TestCase):
    """Test suite for data collection functionality"""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir)

    @patch('cv2.VideoCapture')
    def test_data_collector_init(self, mock_video_capture):
        """Test ASLDataCollector initialization"""
        from data_collection import ASLDataCollector

        collector = ASLDataCollector(self.temp_dir)
        self.assertEqual(collector.output_dir, self.temp_dir)
        self.assertEqual(len(collector.asl_letters), 26)

    def test_landmark_normalization(self):
        """Test landmark normalization function"""
        from data_collection import ASLDataCollector

        collector = ASLDataCollector()

        # Mock landmarks
        mock_landmarks = Mock()
        mock_landmarks.landmark = []
        for i in range(21):
            landmark = Mock()
            landmark.x = 0.5 + np.random.normal(0, 0.1)
            landmark.y = 0.5 + np.random.normal(0, 0.1) 
            landmark.z = np.random.normal(0, 0.01)
            mock_landmarks.landmark.append(landmark)

        normalized = collector.normalize_landmarks(mock_landmarks)
        self.assertIsNotNone(normalized)
        self.assertEqual(len(normalized), 21)
        self.assertEqual(len(normalized[0]), 3)  # x, y, z coordinates

class TestModelTraining(unittest.TestCase):
    """Test suite for model training functionality"""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.create_test_dataset()

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir)

    def create_test_dataset(self):
        """Create a small test dataset"""
        test_data = []
        for letter in ["A", "B", "C"]:  # Small subset for testing
            for i in range(10):  # 10 samples per letter
                landmarks = []
                for j in range(21):
                    landmarks.append([
                        np.random.random(),
                        np.random.random(), 
                        np.random.normal(0, 0.01)
                    ])

                sample = {
                    "landmarks": landmarks,
                    "label": letter,
                    "timestamp": "2023-01-01T00:00:00",
                    "sample_id": f"{letter}_{i:04d}"
                }
                test_data.append(sample)

        # Save test dataset
        dataset_file = os.path.join(self.temp_dir, "complete_asl_dataset.json")
        with open(dataset_file, 'w') as f:
            json.dump(test_data, f)

    def test_dataset_loading(self):
        """Test dataset loading functionality"""
        from model_training import ASLModelTrainer

        trainer = ASLModelTrainer(self.temp_dir, self.temp_dir)
        X, y = trainer.load_dataset()

        self.assertEqual(len(X), 30)  # 3 letters * 10 samples
        self.assertEqual(X.shape[1], 63)  # 21 landmarks * 3 coordinates
        self.assertEqual(len(np.unique(y)), 3)  # 3 unique labels

    def test_data_preprocessing(self):
        """Test data preprocessing pipeline"""
        from model_training import ASLModelTrainer

        trainer = ASLModelTrainer(self.temp_dir, self.temp_dir)
        X, y = trainer.load_dataset()

        (X_train, X_val, X_test), (y_train, y_val, y_test), encoder = trainer.preprocess_data(X, y)

        # Check shapes
        self.assertGreater(len(X_train), 0)
        self.assertGreater(len(X_val), 0)
        self.assertGreater(len(X_test), 0)

        # Check normalization
        self.assertAlmostEqual(X_train.mean(), 0, places=1)
        self.assertAlmostEqual(X_train.std(), 1, places=1)

class TestFrontendIntegration(unittest.TestCase):
    """Test frontend integration functionality"""

    @patch('requests.post')
    def test_javascript_api_calls(self, mock_post):
        """Test JavaScript API integration"""
        mock_response = Mock()
        mock_response.json.return_value = {
            "predicted_letter": "A",
            "confidence": 0.95,
            "processing_time": 0.015
        }
        mock_post.return_value = mock_response

        # This would be called from JavaScript
        payload = {"landmarks": [[0.5, 0.5, 0.0]] * 21}
        response = requests.post("http://localhost:8000/predict", json=payload)

        self.assertEqual(response.json()["predicted_letter"], "A")

def run_performance_tests():
    """Run performance benchmarks"""
    import time
    import statistics

    print("Running performance tests...")

    # Test prediction latency
    latencies = []
    for i in range(100):
        landmarks = [[np.random.random(), np.random.random(), np.random.normal(0, 0.01)] for _ in range(21)]

        start_time = time.time()
        try:
            response = requests.post("http://localhost:8000/predict", 
                                   json={"landmarks": landmarks}, 
                                   timeout=1.0)
            if response.status_code == 200:
                latency = time.time() - start_time
                latencies.append(latency * 1000)  # Convert to ms
        except requests.exceptions.RequestException:
            continue

    if latencies:
        print(f"Prediction Latency Statistics (n={len(latencies)}):")
        print(f"  Mean: {statistics.mean(latencies):.2f} ms")
        print(f"  Median: {statistics.median(latencies):.2f} ms") 
        print(f"  Min: {min(latencies):.2f} ms")
        print(f"  Max: {max(latencies):.2f} ms")
        print(f"  95th percentile: {np.percentile(latencies, 95):.2f} ms")
    else:
        print("No successful predictions recorded")

def run_load_tests():
    """Run load testing"""
    import concurrent.futures
    import threading

    print("Running load tests...")

    def make_prediction():
        landmarks = [[np.random.random(), np.random.random(), np.random.normal(0, 0.01)] for _ in range(21)]
        try:
            response = requests.post("http://localhost:8000/predict", 
                                   json={"landmarks": landmarks}, 
                                   timeout=5.0)
            return response.status_code == 200
        except:
            return False

    # Test concurrent requests
    for num_workers in [1, 5, 10, 20]:
        success_count = 0
        start_time = time.time()

        with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = [executor.submit(make_prediction) for _ in range(50)]
            for future in concurrent.futures.as_completed(futures):
                if future.result():
                    success_count += 1

        duration = time.time() - start_time
        success_rate = success_count / 50 * 100
        requests_per_second = 50 / duration

        print(f"Workers: {num_workers:2d} | Success: {success_rate:5.1f}% | RPS: {requests_per_second:5.1f}")

if __name__ == "__main__":
    # Run unit tests
    unittest.main(argv=[''], exit=False, verbosity=2)

    # Run performance tests
    try:
        run_performance_tests()
        run_load_tests()
    except Exception as e:
        print(f"Performance tests failed: {e}")
        print("Make sure the API server is running on localhost:8000")
