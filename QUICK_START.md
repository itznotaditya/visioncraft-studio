# Quick Start Guide

Get the Multi Vision-Language Captioning System running in **under 10 minutes**.

## ⚡ Fast Track Installation

### Step 1: Install Dependencies (5 minutes)

**Backend:**
```bash
cd multi-vision-caption-system
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt'); nltk.download('wordnet')"
```

**Frontend:**
```bash
cd frontend
npm install
cd ..
```

### Step 2: Start the System (1 minute)

**Option A: Automatic (Windows)**
```bash
start_system.bat
```

**Option B: Manual (2 terminals)**

Terminal 1:
```bash
venv\Scripts\activate
cd backend
python app.py
```

Terminal 2:
```bash
cd frontend
npm start
```

### Step 3: Access the Application

Open browser: **http://localhost:3000**

## 🎯 First Test

1. Click **"Image Captioning"** tab
2. Upload any image from your computer
3. Select style: **"Descriptive"**
4. Click **"Generate Caption"**
5. View results and click 🔊 to hear the caption

## 📁 Project Files Created

```
multi-vision-caption-system/
├── backend/               ✅ Flask API (Python)
├── frontend/              ✅ React UI (JavaScript)
├── data/                  ✅ Medical corpus
├── requirements.txt       ✅ Python packages
├── README.md             ✅ Full documentation
├── SETUP_GUIDE.md        ✅ Detailed setup
├── EXAMPLES.md           ✅ Usage examples
├── PROJECT_SUMMARY.md    ✅ Project overview
└── start_system.bat      ✅ Startup script
```

## 🔍 What's Included

### Backend Modules
- ✅ **Image Captioning**: BLIP + Flan-T5 + LoRA
- ✅ **Video Captioning**: Vid2Seq frame analysis
- ✅ **Surveillance**: Scene detection + timestamps
- ✅ **Medical**: MedCLIP + FAISS retrieval

### Frontend Features
- ✅ **4-Tab Interface**: Clean, modern UI
- ✅ **File Upload**: Drag & drop support
- ✅ **Style Selection**: 5 caption styles
- ✅ **TTS Playback**: Hear captions
- ✅ **Timeline View**: Surveillance events
- ✅ **Confidence Scores**: Medical findings

### Utilities
- ✅ **Logging**: All requests tracked
- ✅ **Metrics**: Performance monitoring
- ✅ **Evaluation**: BLEU, ROUGE, CIDEr
- ✅ **Training**: Fine-tuning scripts

## 🎮 Try All Modules

### Image Captioning
1. Tab: **Image Captioning**
2. Upload: Any photo (JPG, PNG)
3. Style: Choose from 5 options
4. Result: Base + 5 stylistic variants

### Video Captioning
1. Tab: **Video Captioning**
2. Upload: Short video (MP4, AVI)
3. Result: Concise summary + frame captions

### Surveillance
1. Tab: **Surveillance**
2. Upload: Surveillance footage
3. Result: Timestamped events + SRT download

### Medical Imaging
1. Tab: **Medical Imaging**
2. Upload: X-ray image
3. Result: Top-5 similar findings + confidence

## 🛠️ Troubleshooting

### Backend won't start?
```bash
# Check Python version
python --version  # Should be 3.9+

# Reinstall dependencies
pip install -r requirements.txt --force-reinstall
```

### Frontend won't start?
```bash
# Clear and reinstall
cd frontend
rm -rf node_modules package-lock.json
npm install
```

### CUDA errors?
```bash
# Use CPU mode
set CUDA_VISIBLE_DEVICES=-1
```

## 📊 Check System Health

Visit: **http://localhost:5000/health**

Should return:
```json
{
  "status": "healthy",
  "modules": {
    "image": "ready",
    "video": "ready",
    "surveillance": "ready",
    "medical": "ready"
  }
}
```

## 🎓 Next Steps

1. **Read README.md** - Full documentation
2. **See EXAMPLES.md** - API usage examples
3. **Try Training** - Fine-tune on your data
4. **Run Evaluation** - Compare models
5. **Customize** - Modify for your needs

## 💡 Tips

- **GPU Recommended**: RTX 3050 or better
- **First Run**: Models download automatically (~2GB)
- **Sample Images**: Use your own or download from Unsplash
- **Video Length**: Keep under 5 minutes for best results
- **Medical Images**: Chest X-rays work best

## 🚀 You're Ready!

The complete system is now running. Explore all four modules and check the documentation for advanced features.

**Happy Captioning! 🎉**
