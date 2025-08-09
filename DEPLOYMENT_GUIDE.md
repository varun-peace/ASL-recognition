# ASL Recognition Deployment Guide

This guide covers various deployment options for the ASL Recognition application.

## Prerequisites

- Docker and Docker Compose installed
- Git for version control
- Basic understanding of containerization

## Local Development

### Quick Setup
```bash
git clone <repository-url>
cd sign-language-app
chmod +x setup.sh
./setup.sh
```

### Manual Setup
```bash
# Python environment
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Install TensorFlow.js converter
pip install tensorflowjs

# Start backend
python prediction_api.py

# Serve frontend (separate terminal)
cd frontend
python -m http.server 3000
```

## Docker Deployment

### Single Container (Backend Only)
```bash
# Build image
docker build -t asl-recognition-backend .

# Run container
docker run -p 8000:8000   -v $(pwd)/models:/app/models   -v $(pwd)/data:/app/data   asl-recognition-backend
```

### Multi-Container (Full Stack)
```bash
# Build and start all services
docker-compose up --build

# Run in background
docker-compose up -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down
```

### Production Docker Compose
```yaml
version: '3.8'

services:
  asl-backend:
    build: 
      context: .
      dockerfile: Dockerfile.prod
    container_name: asl-backend-prod
    ports:
      - "8000:8000"
    environment:
      - PYTHONPATH=/app
      - TF_CPP_MIN_LOG_LEVEL=2
      - DEBUG=false
      - WORKERS=4
    volumes:
      - models_data:/app/models
      - app_logs:/app/logs
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3

  nginx:
    image: nginx:alpine
    container_name: asl-nginx-prod
    ports:
      - "80:80"
      - "443:443"
    volumes:
      - ./frontend:/usr/share/nginx/html
      - ./nginx/nginx.conf:/etc/nginx/nginx.conf
      - ./nginx/ssl:/etc/nginx/ssl
    depends_on:
      - asl-backend
    restart: unless-stopped

volumes:
  models_data:
  app_logs:
```

## Cloud Deployment

### AWS ECS (Elastic Container Service)

1. **Create ECR Repository**
```bash
aws ecr create-repository --repository-name asl-recognition
```

2. **Build and Push Image**
```bash
# Get login token
aws ecr get-login-password --region us-west-2 | docker login --username AWS --password-stdin <account-id>.dkr.ecr.us-west-2.amazonaws.com

# Build and tag
docker build -t asl-recognition .
docker tag asl-recognition:latest <account-id>.dkr.ecr.us-west-2.amazonaws.com/asl-recognition:latest

# Push
docker push <account-id>.dkr.ecr.us-west-2.amazonaws.com/asl-recognition:latest
```

3. **ECS Task Definition** (`ecs-task-definition.json`)
```json
{
  "family": "asl-recognition",
  "networkMode": "awsvpc",
  "requiresCompatibilities": ["FARGATE"],
  "cpu": "1024",
  "memory": "2048",
  "executionRoleArn": "arn:aws:iam::<account>:role/ecsTaskExecutionRole",
  "containerDefinitions": [
    {
      "name": "asl-backend",
      "image": "<account-id>.dkr.ecr.us-west-2.amazonaws.com/asl-recognition:latest",
      "portMappings": [
        {
          "containerPort": 8000,
          "protocol": "tcp"
        }
      ],
      "environment": [
        {"name": "PYTHONPATH", "value": "/app"},
        {"name": "TF_CPP_MIN_LOG_LEVEL", "value": "2"}
      ],
      "logConfiguration": {
        "logDriver": "awslogs",
        "options": {
          "awslogs-group": "/ecs/asl-recognition",
          "awslogs-region": "us-west-2",
          "awslogs-stream-prefix": "ecs"
        }
      },
      "healthCheck": {
        "command": ["CMD-SHELL", "curl -f http://localhost:8000/health || exit 1"],
        "interval": 30,
        "timeout": 5,
        "retries": 3
      }
    }
  ]
}
```

### Google Cloud Run

1. **Build and Push to Container Registry**
```bash
# Configure Docker
gcloud auth configure-docker

# Build and push
docker build -t gcr.io/[PROJECT_ID]/asl-recognition .
docker push gcr.io/[PROJECT_ID]/asl-recognition
```

2. **Deploy to Cloud Run**
```bash
gcloud run deploy asl-recognition   --image gcr.io/[PROJECT_ID]/asl-recognition   --platform managed   --region us-central1   --allow-unauthenticated   --memory 2Gi   --cpu 2   --port 8000
```

### Azure Container Instances

1. **Create Resource Group**
```bash
az group create --name asl-recognition-rg --location eastus
```

2. **Deploy Container**
```bash
az container create   --resource-group asl-recognition-rg   --name asl-recognition   --image your-registry/asl-recognition:latest   --cpu 2   --memory 4   --ports 8000   --ip-address public   --environment-variables PYTHONPATH=/app TF_CPP_MIN_LOG_LEVEL=2
```

## Kubernetes Deployment

### Namespace and ConfigMap
```yaml
# k8s/namespace.yaml
apiVersion: v1
kind: Namespace
metadata:
  name: asl-recognition

---
# k8s/configmap.yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: asl-config
  namespace: asl-recognition
data:
  PYTHONPATH: "/app"
  TF_CPP_MIN_LOG_LEVEL: "2"
```

### Deployment
```yaml
# k8s/deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: asl-recognition-backend
  namespace: asl-recognition
spec:
  replicas: 3
  selector:
    matchLabels:
      app: asl-recognition-backend
  template:
    metadata:
      labels:
        app: asl-recognition-backend
    spec:
      containers:
      - name: backend
        image: your-registry/asl-recognition:latest
        ports:
        - containerPort: 8000
        envFrom:
        - configMapRef:
            name: asl-config
        resources:
          requests:
            memory: "1Gi"
            cpu: "500m"
          limits:
            memory: "2Gi"
            cpu: "1000m"
        livenessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 30
          periodSeconds: 10
        readinessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 5
          periodSeconds: 5
```

### Service and Ingress
```yaml
# k8s/service.yaml
apiVersion: v1
kind: Service
metadata:
  name: asl-recognition-service
  namespace: asl-recognition
spec:
  selector:
    app: asl-recognition-backend
  ports:
  - protocol: TCP
    port: 80
    targetPort: 8000
  type: ClusterIP

---
# k8s/ingress.yaml
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata:
  name: asl-recognition-ingress
  namespace: asl-recognition
  annotations:
    nginx.ingress.kubernetes.io/rewrite-target: /
spec:
  rules:
  - host: asl.yourdomain.com
    http:
      paths:
      - path: /api
        pathType: Prefix
        backend:
          service:
            name: asl-recognition-service
            port:
              number: 80
```

## Environment Variables

### Backend Configuration
```bash
# Core settings
PYTHONPATH=/app
TF_CPP_MIN_LOG_LEVEL=2
DEBUG=false

# API settings  
API_HOST=0.0.0.0
API_PORT=8000
WORKERS=4

# Model settings
MODEL_PATH=/app/models
DATA_PATH=/app/data
CONFIDENCE_THRESHOLD=0.7

# Security
ENABLE_CORS=true
ALLOWED_ORIGINS=["https://yourdomain.com"]
API_RATE_LIMIT=100

# Logging
LOG_LEVEL=INFO
LOG_FORMAT=json
```

### Frontend Configuration
```javascript
// config.js
window.CONFIG = {
    API_BASE_URL: process.env.NODE_ENV === 'production' 
        ? 'https://api.yourdomain.com' 
        : 'http://localhost:8000',

    CONFIDENCE_THRESHOLD: 0.7,
    MAX_FPS: 30,
    ENABLE_ANALYTICS: false,

    MEDIAPIPE_CONFIG: {
        modelComplexity: 1,
        minDetectionConfidence: 0.5,
        minTrackingConfidence: 0.5
    }
};
```

## SSL/TLS Configuration

### Nginx SSL Setup
```nginx
server {
    listen 443 ssl http2;
    server_name yourdomain.com;

    ssl_certificate /etc/nginx/ssl/cert.pem;
    ssl_certificate_key /etc/nginx/ssl/key.pem;

    ssl_protocols TLSv1.2 TLSv1.3;
    ssl_ciphers HIGH:!aNULL:!MD5;
    ssl_prefer_server_ciphers on;

    location / {
        root /usr/share/nginx/html;
        index index.html;
        try_files $uri $uri/ /index.html;
    }

    location /api/ {
        proxy_pass http://asl-backend:8000/;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }
}

# Redirect HTTP to HTTPS
server {
    listen 80;
    server_name yourdomain.com;
    return 301 https://$server_name$request_uri;
}
```

## Monitoring and Logging

### Health Check Endpoint
The `/health` endpoint provides comprehensive health information:
```json
{
  "status": "healthy",
  "model_loaded": true,
  "version": "1.0.0",
  "uptime": 3600,
  "memory_usage": "245MB",
  "gpu_available": false,
  "last_prediction": "2023-10-01T12:00:00Z"
}
```

### Logging Configuration
```python
# logging_config.py
LOGGING_CONFIG = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "default": {
            "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        },
        "json": {
            "format": "%(asctime)s %(name)s %(levelname)s %(message)s",
            "class": "pythonjsonlogger.jsonlogger.JsonFormatter",
        },
    },
    "handlers": {
        "default": {
            "formatter": "default",
            "class": "logging.StreamHandler",
            "stream": "ext://sys.stdout",
        },
        "file": {
            "formatter": "json",
            "class": "logging.FileHandler",
            "filename": "logs/app.log",
        },
    },
    "root": {
        "level": "INFO",
        "handlers": ["default", "file"],
    },
}
```

### Prometheus Metrics
```python
from prometheus_client import Counter, Histogram, generate_latest

prediction_counter = Counter('asl_predictions_total', 'Total predictions made')
prediction_latency = Histogram('asl_prediction_duration_seconds', 'Prediction latency')

@app.get("/metrics")
async def metrics():
    return Response(generate_latest(), media_type="text/plain")
```

## Performance Optimization

### Backend Optimizations
- Use GPU acceleration when available
- Implement model caching and warming
- Add connection pooling for database
- Configure appropriate worker processes
- Enable gzip compression

### Frontend Optimizations  
- Implement service worker for caching
- Use WebGL acceleration for TensorFlow.js
- Optimize video resolution and frame rate
- Add loading states and progressive enhancement
- Implement error boundaries and fallbacks

## Security Considerations

### API Security
- Implement rate limiting
- Add API key authentication for production
- Validate all input data
- Use HTTPS in production
- Configure CORS appropriately

### Container Security
- Use minimal base images
- Run as non-root user
- Regular security updates
- Scan images for vulnerabilities
- Limit container capabilities

### Data Privacy
- Process video locally when possible
- Don't store user video data
- Implement data retention policies
- Add privacy controls for users
- Comply with GDPR/CCPA requirements

## Backup and Recovery

### Database Backups
```bash
# Backup models and data
tar -czf backup-$(date +%Y%m%d).tar.gz models/ data/

# Automated backup script
#!/bin/bash
BACKUP_DIR="/backups"
DATE=$(date +%Y%m%d-%H%M%S)
tar -czf "$BACKUP_DIR/asl-backup-$DATE.tar.gz" models/ data/ logs/
find "$BACKUP_DIR" -name "*.tar.gz" -mtime +7 -delete
```

### Disaster Recovery
1. Store backups in multiple locations
2. Test recovery procedures regularly
3. Document recovery steps
4. Monitor backup completion
5. Maintain infrastructure as code

## Troubleshooting

### Common Issues

**Container fails to start:**
- Check resource limits
- Verify environment variables
- Review container logs
- Test model loading

**High memory usage:**
- Monitor TensorFlow memory allocation
- Implement model optimization
- Check for memory leaks
- Adjust batch sizes

**Slow predictions:**
- Profile inference pipeline
- Check GPU utilization
- Optimize preprocessing
- Consider model quantization

**Network connectivity:**
- Verify service discovery
- Check firewall rules
- Test load balancer health
- Review DNS configuration
