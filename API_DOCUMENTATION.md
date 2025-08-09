# ASL Recognition API Documentation

## Overview

The ASL Recognition API provides endpoints for real-time American Sign Language recognition using hand landmarks extracted from images or video frames.

## Base URL

```
http://localhost:8000
```

## Authentication

Currently, no authentication is required for API access. In production, consider implementing API keys or OAuth2.

## Endpoints

### Health Check

#### `GET /`
Basic health check endpoint.

**Response:**
```json
{
  "message": "ASL Recognition API is running",
  "status": "healthy"
}
```

#### `GET /health`
Detailed health check with model status.

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "version": "1.0.0"
}
```

### Prediction

#### `POST /predict`
Predict ASL letter from hand landmarks.

**Request Body:**
```json
{
  "landmarks": [
    [0.5, 0.5, 0.0],
    [0.52, 0.48, -0.01],
    ...  // 21 landmarks total
  ]
}
```

**Response:**
```json
{
  "predicted_letter": "A",
  "confidence": 0.95,
  "all_predictions": {
    "A": 0.95,
    "B": 0.02,
    "C": 0.01,
    ...
  },
  "processing_time": 0.015
}
```

**Error Responses:**
- `400`: Invalid landmarks data
- `503`: Model not loaded

### Landmark Extraction

#### `POST /extract_landmarks`
Extract hand landmarks from an image.

**Request Body:**
```json
{
  "image_data": "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQEAAA..."
}
```

**Response:**
```json
{
  "landmarks": [
    [
      [0.5, 0.5, 0.0],
      [0.52, 0.48, -0.01],
      ...  // 21 landmarks
    ]
  ],
  "hands_detected": 1
}
```

### Model Information

#### `GET /model/info`
Get information about the loaded model.

**Response:**
```json
{
  "name": "ASL Alphabet Classifier",
  "version": "1.0.0",
  "input_shape": [null, 63],
  "output_classes": 26,
  "classes": ["A", "B", "C", ..., "Z"],
  "description": "CNN model trained on ASL hand landmarks"
}
```

## Data Formats

### Hand Landmarks
Hand landmarks are represented as an array of 21 3D points:
- Each point has [x, y, z] coordinates
- Coordinates are normalized to [0, 1] range
- Z-coordinate represents depth relative to wrist

### Landmark Indices
```
0: WRIST
1-4: THUMB (CMC, MCP, IP, TIP)
5-8: INDEX (MCP, PIP, DIP, TIP)  
9-12: MIDDLE (MCP, PIP, DIP, TIP)
13-16: RING (MCP, PIP, DIP, TIP)
17-20: PINKY (MCP, PIP, DIP, TIP)
```

## Error Handling

All endpoints return appropriate HTTP status codes:

- `200`: Success
- `400`: Bad Request (invalid input)
- `422`: Unprocessable Entity (validation error)
- `500`: Internal Server Error
- `503`: Service Unavailable (model not loaded)

Error responses include details:
```json
{
  "detail": "Error description",
  "error_code": "INVALID_LANDMARKS"
}
```

## Rate Limiting

Currently no rate limiting is implemented. Consider adding rate limiting for production use.

## CORS

Cross-Origin Resource Sharing (CORS) is enabled for all origins to support web applications.

## Python Client Example

```python
import requests
import numpy as np

class ASLClient:
    def __init__(self, base_url="http://localhost:8000"):
        self.base_url = base_url

    def predict(self, landmarks):
        """Predict ASL letter from landmarks"""
        response = requests.post(
            f"{self.base_url}/predict",
            json={"landmarks": landmarks.tolist()}
        )
        response.raise_for_status()
        return response.json()

    def extract_landmarks(self, image_base64):
        """Extract landmarks from base64 image"""
        response = requests.post(
            f"{self.base_url}/extract_landmarks",
            json={"image_data": image_base64}
        )
        response.raise_for_status()
        return response.json()

    def health_check(self):
        """Check API health"""
        response = requests.get(f"{self.base_url}/health")
        response.raise_for_status()
        return response.json()

# Usage
client = ASLClient()
health = client.health_check()
print(f"API Status: {health['status']}")
```

## JavaScript Client Example

```javascript
class ASLClient {
    constructor(baseURL = 'http://localhost:8000') {
        this.baseURL = baseURL;
    }

    async predict(landmarks) {
        const response = await fetch(`${this.baseURL}/predict`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ landmarks })
        });

        if (!response.ok) {
            throw new Error(`Prediction failed: ${response.statusText}`);
        }

        return response.json();
    }

    async extractLandmarks(imageData) {
        const response = await fetch(`${this.baseURL}/extract_landmarks`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ image_data: imageData })
        });

        if (!response.ok) {
            throw new Error(`Landmark extraction failed: ${response.statusText}`);
        }

        return response.json();
    }
}

// Usage
const client = new ASLClient();
const result = await client.predict(handLandmarks);
console.log(`Predicted: ${result.predicted_letter}`);
```
