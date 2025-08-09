#!/bin/bash

# ASL Recognition System Setup Script

echo "🚀 Setting up ASL Recognition System..."

# Create directory structure
echo "📁 Creating directory structure..."
mkdir -p data/raw data/processed models/tfjs_model logs frontend utils

# Python virtual environment setup
echo "🐍 Setting up Python environment..."
python3 -m venv venv
source venv/bin/activate

# Install Python dependencies
echo "📦 Installing Python dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# Install TensorFlow.js converter
echo "🔄 Installing TensorFlow.js converter..."
pip install tensorflowjs

# Install Node.js dependencies (if package.json exists)
if [ -f "package.json" ]; then
    echo "📦 Installing Node.js dependencies..."
    npm install
fi

# Set up pre-commit hooks
echo "🔧 Setting up development tools..."
pip install pre-commit
pre-commit install || echo "Pre-commit hooks not configured"

# Create sample configuration files
echo "⚙️  Creating configuration files..."

# Environment variables
cat > .env << EOL
# ASL Recognition Environment Variables
PYTHONPATH=.
TF_CPP_MIN_LOG_LEVEL=2
MODEL_PATH=models/
DATA_PATH=data/
API_HOST=0.0.0.0
API_PORT=8000
ENABLE_CORS=true
DEBUG=false
EOL

# Logging configuration
cat > logging.conf << EOL
[loggers]
keys=root,asl

[handlers]
keys=consoleHandler,fileHandler

[formatters]
keys=simpleFormatter

[logger_root]
level=INFO
handlers=consoleHandler

[logger_asl]
level=DEBUG
handlers=consoleHandler,fileHandler
qualname=asl
propagate=0

[handler_consoleHandler]
class=StreamHandler
level=INFO
formatter=simpleFormatter
args=(sys.stdout,)

[handler_fileHandler]
class=FileHandler
level=DEBUG
formatter=simpleFormatter
args=('logs/app.log',)

[formatter_simpleFormatter]
format=%(asctime)s - %(name)s - %(levelname)s - %(message)s
datefmt=%Y-%m-%d %H:%M:%S
EOL

# Make scripts executable
chmod +x data_collection.py
chmod +x model_training.py

echo "✅ Setup completed!"
echo ""
echo "📋 Next steps:"
echo "1. Activate virtual environment: source venv/bin/activate"
echo "2. Collect training data: python data_collection.py"
echo "3. Train model: python model_training.py"
echo "4. Start API server: python prediction_api.py"
echo "5. Or use Docker: docker-compose up --build"
echo ""
echo "🌟 For development:"
echo "- Frontend: Open frontend/index.html in browser"
echo "- API docs: http://localhost:8000/docs"
echo "- Health check: http://localhost:8000/health"
