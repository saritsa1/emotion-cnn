# 🚀 Deployment Guide

## 📋 Overview

This guide covers deployment options for the Emotion Detection AI system.

## 🌐 Web Application Deployment

### Option 1: Local Streamlit App

```bash
# Install dependencies
pip install -r requirements.txt

# Run Streamlit app
streamlit run app.py

# Access at http://localhost:8501
```

### Option 2: Streamlit Cloud

1. **Push to GitHub**
```bash
git add .
git commit -m "Ready for deployment"
git push origin main
```

2. **Deploy to Streamlit Cloud**
- Go to [share.streamlit.io](https://share.streamlit.io)
- Connect your GitHub repository
- Select `app.py` as main file
- Deploy!

### Option 3: Railway/Heroku

Create `Procfile`:
```
web: streamlit run app.py --server.port $PORT --server.address 0.0.0.0
```

## 🔌 API Deployment

### Option 1: Local FastAPI Server

```bash
# Install dependencies
pip install -r requirements.txt

# Run API server
python api.py

# API available at http://localhost:8000
# Docs at http://localhost:8000/docs
```

### Option 2: Docker Deployment

Create `Dockerfile`:
```dockerfile
FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
```

Build and run:
```bash
docker build -t emotion-detection-api .
docker run -p 8000:8000 emotion-detection-api
```

### Option 3: Cloud Deployment

#### Railway
```bash
# Install Railway CLI
npm install -g @railway/cli

# Login and deploy
railway login
railway init
railway up
```

#### Heroku
```bash
# Install Heroku CLI
heroku create your-app-name

# Set buildpack
heroku buildpacks:set heroku/python

# Deploy
git push heroku main
```

#### AWS EC2

1. **Launch EC2 instance** (Ubuntu 20.04 LTS)
2. **Setup environment**:
```bash
sudo apt update
sudo apt install python3-pip python3-venv nginx

git clone <your-repo>
cd emotion-cnn
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

3. **Setup systemd service**:
```bash
sudo nano /etc/systemd/system/emotion-api.service
```

Content:
```ini
[Unit]
Description=Emotion Detection API
After=network.target

[Service]
User=ubuntu
WorkingDirectory=/home/ubuntu/emotion-cnn
Environment=PATH=/home/ubuntu/emotion-cnn/venv/bin
ExecStart=/home/ubuntu/emotion-cnn/venv/bin/python api.py
Restart=always

[Install]
WantedBy=multi-user.target
```

4. **Start service**:
```bash
sudo systemctl start emotion-api
sudo systemctl enable emotion-api
```

## 🔧 Configuration

### Environment Variables

Create `.env` file:
```bash
# API Configuration
API_HOST=0.0.0.0
API_PORT=8000
API_DEBUG=false

# Model Configuration
MODEL_DIR=model
RESULTS_DIR=results

# Security
SECRET_KEY=your-secret-key-here
CORS_ORIGINS=http://localhost:3000,https://yourdomain.com
```

### Production Settings

Update `config.py` for production:
```python
# Production configurations
@dataclass
class ProductionConfig:
    debug: bool = False
    log_level: str = "INFO"
    max_workers: int = 4
    timeout: int = 30
```

## 🔒 Security Considerations

### API Security

1. **Authentication** (add to `api.py`):
```python
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer

security = HTTPBearer()

async def verify_token(token: str = Depends(security)):
    # Verify JWT token here
    if not validate_token(token.credentials):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token"
        )
    return token
```

2. **Rate Limiting**:
```python
from slowapi import Limiter
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)

@app.post("/predict")
@limiter.limit("10/minute")
async def predict_emotion(...):
    # Your prediction logic
```

3. **Input Validation**:
```python
from pydantic import validator

class PredictionRequest(BaseModel):
    image_data: str
    
    @validator('image_data')
    def validate_image(cls, v):
        # Validate base64 image
        if not is_valid_base64_image(v):
            raise ValueError("Invalid image data")
        return v
```

## 📊 Monitoring

### Health Checks

Add to `api.py`:
```python
@app.get("/health/detailed")
async def detailed_health():
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow(),
        "models_loaded": len(models_cache),
        "memory_usage": psutil.virtual_memory().percent,
        "cpu_usage": psutil.cpu_percent(),
        "disk_usage": psutil.disk_usage('/').percent
    }
```

### Logging

Configure logging:
```python
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('app.log'),
        logging.StreamHandler()
    ]
)
```

## 🎯 Performance Optimization

### Model Optimization

1. **TensorFlow Lite Conversion**:
```python
# Convert to TensorFlow Lite
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

with open('model.tflite', 'wb') as f:
    f.write(tflite_model)
```

2. **Model Quantization**:
```python
def quantize_model(model_path):
    model = load_model(model_path)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    
    quantized_model = converter.convert()
    return quantized_model
```

### Caching

Add Redis caching:
```python
import redis
import pickle

redis_client = redis.Redis(host='localhost', port=6379, db=0)

def cache_prediction(image_hash, prediction):
    redis_client.setex(
        f"pred:{image_hash}", 
        3600,  # 1 hour TTL
        pickle.dumps(prediction)
    )
```

## 🌍 CDN and Static Files

### Serving Static Files

For production, use Nginx:

```nginx
server {
    listen 80;
    server_name your-domain.com;

    location /static/ {
        alias /path/to/emotion-cnn/static/;
        expires 1y;
        add_header Cache-Control "public, immutable";
    }

    location /api/ {
        proxy_pass http://localhost:8000/;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }
}
```

## 🔍 Testing

### Load Testing

Use `locust` for API load testing:

```python
# locustfile.py
from locust import HttpUser, task, between

class EmotionAPIUser(HttpUser):
    wait_time = between(1, 3)
    
    @task
    def predict_emotion(self):
        with open("test_image.jpg", "rb") as f:
            files = {"file": f}
            self.client.post("/predict", files=files)
```

Run load test:
```bash
locust -f locustfile.py --host=http://localhost:8000
```

## 📱 Mobile Deployment

### React Native Integration

```javascript
// API service
const predictEmotion = async (imageUri) => {
  const formData = new FormData();
  formData.append('file', {
    uri: imageUri,
    type: 'image/jpeg',
    name: 'emotion.jpg',
  });

  const response = await fetch('http://your-api.com/predict', {
    method: 'POST',
    body: formData,
    headers: {
      'Content-Type': 'multipart/form-data',
    },
  });

  return response.json();
};
```

## 🚀 CI/CD Pipeline

### GitHub Actions

Create `.github/workflows/deploy.yml`:

```yaml
name: Deploy to Production

on:
  push:
    branches: [main]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      - name: Set up Python
        uses: actions/setup-python@v2
        with:
          python-version: 3.9
      - name: Install dependencies
        run: |
          pip install -r requirements.txt
      - name: Run tests
        run: |
          python -m pytest tests/

  deploy:
    needs: test
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      - name: Deploy to Railway
        uses: railway-app/railway-action@v1
        with:
          api-token: ${{ secrets.RAILWAY_TOKEN }}
```

## 📞 Support

For deployment issues:
1. Check logs: `tail -f app.log`
2. Verify environment variables
3. Test API endpoints manually
4. Monitor system resources

---

🎉 **Your Emotion Detection AI is now production-ready!**
