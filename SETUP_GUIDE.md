# Setup Guide - Multi Vision-Language Captioning System

This guide will walk you through setting up and running the complete system.

## 📋 Prerequisites

### Hardware Requirements
- **GPU**: NVIDIA RTX 3050 or better (4GB+ VRAM)
- **RAM**: 16GB minimum
- **Storage**: 20GB free space (for models and dependencies)

### Software Requirements
- **Python**: 3.9 or higher
- **Node.js**: 16.x or higher
- **npm**: 8.x or higher
- **CUDA**: 11.7+ (for GPU support)

## 🔧 Step-by-Step Installation

### Step 1: Clone/Download Project

```bash
# If using git
git clone <repository-url>
cd multi-vision-caption-system

# Or extract the downloaded ZIP file
```

### Step 2: Backend Setup

#### 2.1 Create Virtual Environment

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**Linux/Mac:**
```bash
python3 -m venv venv
source venv/bin/activate
```

#### 2.2 Install Python Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Note**: This will download ~5GB of packages. Ensure stable internet connection.

#### 2.3 Download NLTK Data

```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('wordnet'); nltk.download('omw-1.4')"
```

#### 2.4 Verify Installation

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

Expected output:
```
PyTorch: 2.0.1
CUDA: True  # or False if no GPU
```

### Step 3: Frontend Setup

#### 3.1 Install Node Dependencies

```bash
cd frontend
npm install
```

**Note**: This will download ~300MB of packages.

#### 3.2 Verify Installation

```bash
npm list react react-dom
```

### Step 4: Create Required Directories

```bash
# From project root
mkdir -p uploads outputs logs models data
```

**Windows (PowerShell):**
```powershell
New-Item -ItemType Directory -Force -Path uploads, outputs, logs, models, data
```

## 🚀 Running the System

### Option 1: Run Both Servers Separately (Recommended for Development)

#### Terminal 1 - Backend

```bash
# Activate virtual environment
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Start Flask server
cd backend
python app.py
```

You should see:
```
INFO - Starting Multi Vision-Language Captioning System
INFO - Image Captioner using device: cuda
INFO - Video Captioner using device: cuda
INFO - Surveillance Captioner using device: cuda
INFO - Medical Captioner using device: cuda
INFO - All modules initialized successfully
 * Running on http://0.0.0.0:5000
```

#### Terminal 2 - Frontend

```bash
cd frontend
npm start
```

Browser will automatically open at `http://localhost:3000`

### Option 2: Production Mode

```bash
# Build frontend
cd frontend
npm run build

# Serve with Flask (requires additional configuration)
cd ../backend
python run.py
```

## 🧪 Testing the System

### Test 1: Health Check

Open browser and visit: `http://localhost:5000/health`

Expected response:
```json
{
  "status": "healthy",
  "timestamp": "2024-11-11T03:53:00",
  "modules": {
    "image": "ready",
    "video": "ready",
    "surveillance": "ready",
    "medical": "ready"
  }
}
```

### Test 2: Image Captioning

1. Open `http://localhost:3000`
2. Click "Image Captioning" tab
3. Upload a sample image
4. Select a style (e.g., "Descriptive")
5. Click "Generate Caption"

### Test 3: Medical Captioning

1. Click "Medical Imaging" tab
2. Upload a chest X-ray image
3. Click "Retrieve Captions"
4. View top-5 similar findings

## 🎓 Training (Optional)

### Fine-tune on Flickr30k

```bash
cd backend

# Quick training (1000 samples, 3 epochs)
python train_image_caption.py --mode train --epochs 3 --train_samples 1000

# Full training
python train_image_caption.py --mode train --epochs 10 --train_samples 25000
```

**Note**: Training requires GPU and may take several hours.

### Evaluate Models

```bash
# Evaluate trained model
python train_image_caption.py --mode evaluate --test_samples 100

# Compare models
python evaluate_models.py --num_samples 50
```

Results will be saved to `logs/` directory.

## 📊 Viewing Logs and Metrics

### Application Logs
```bash
# View real-time logs
tail -f logs/app.log  # Linux/Mac
Get-Content logs/app.log -Wait  # Windows PowerShell
```

### Metrics Dashboard
Visit: `http://localhost:5000/metrics`

### CSV Logs
- `logs/metrics.csv` - All inference metrics
- `logs/model_comparison_summary.csv` - Model comparison results

## 🐛 Common Issues and Solutions

### Issue 1: CUDA Out of Memory

**Solution:**
```python
# Edit backend/config.py
TRAINING_CONFIG = {
    'batch_size': 4,  # Reduce from 8
    ...
}
```

Or use CPU mode:
```bash
set CUDA_VISIBLE_DEVICES=-1  # Windows
export CUDA_VISIBLE_DEVICES=-1  # Linux/Mac
```

### Issue 2: Models Not Downloading

**Solution:**
```bash
# Manually download models
python -c "from transformers import BlipProcessor; BlipProcessor.from_pretrained('Salesforce/blip-image-captioning-base')"
```

### Issue 3: Port Already in Use

**Solution:**
```bash
# Change port in backend/config.py
API_CONFIG = {
    'port': 5001,  # Change from 5000
    ...
}

# Update frontend API URL in src/components/*.js
const API_BASE_URL = 'http://localhost:5001';
```

### Issue 4: Frontend Build Errors

**Solution:**
```bash
cd frontend
rm -rf node_modules package-lock.json
npm install
npm start
```

### Issue 5: Missing NLTK Data

**Solution:**
```bash
python
>>> import nltk
>>> nltk.download('all')  # Download all NLTK data
```

## 🔐 Security Notes

For production deployment:

1. **Change Flask secret key**
2. **Enable HTTPS**
3. **Add authentication**
4. **Validate file uploads**
5. **Rate limiting**
6. **Input sanitization**

## 📈 Performance Optimization

### GPU Optimization
```python
# Enable mixed precision (backend/config.py)
USE_FP16 = True
```

### Model Caching
Models are automatically cached in `~/.cache/huggingface/`

### Batch Processing
For multiple images, use batch inference:
```python
# See backend/modules/image_caption.py
# Modify generate_captions() to accept batch
```

## 🆘 Getting Help

1. Check logs in `logs/app.log`
2. Review error messages in browser console (F12)
3. Verify all dependencies are installed
4. Ensure GPU drivers are up to date

## ✅ Verification Checklist

- [ ] Python 3.9+ installed
- [ ] Virtual environment activated
- [ ] All pip packages installed
- [ ] NLTK data downloaded
- [ ] Node.js and npm installed
- [ ] Frontend dependencies installed
- [ ] Required directories created
- [ ] Backend server running on port 5000
- [ ] Frontend running on port 3000
- [ ] Health check returns "healthy"
- [ ] Can upload and process test image

## 🎉 Success!

If all steps completed successfully, you should have:
- Backend API running at `http://localhost:5000`
- Frontend UI at `http://localhost:3000`
- All four captioning modules operational
- Logging and metrics tracking enabled

Proceed to the main README.md for usage instructions.
