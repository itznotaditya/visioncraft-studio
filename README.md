# Multi Vision-Language Captioning System

A comprehensive, production-ready vision-language captioning framework showcasing four independent but modular components for diverse real-world applications.

## 🎯 Project Overview

This system integrates state-of-the-art vision-language models to provide captioning capabilities across multiple domains:

1. **Image Captioning** - BLIP + Flan-T5 + LoRA fine-tuned on Flickr30k
2. **Video Captioning** - Vid2Seq for video summarization
3. **Surveillance Captioning** - Scene detection with timestamped event captions
4. **Medical Image Captioning** - MedCLIP with FAISS-based retrieval

## 🏗️ Architecture

### Backend (Flask + PyTorch)
- **Framework**: Flask REST API
- **Models**: BLIP, Flan-T5, CLIP, Vid2Seq
- **Optimization**: LoRA for parameter-efficient fine-tuning
- **Evaluation**: BLEU, ROUGE-L, CIDEr metrics

### Frontend (React)
- **Framework**: React 18 with Hooks
- **Styling**: TailwindCSS
- **Icons**: Lucide React
- **Features**: Four-tab interface, file upload, TTS playback

## 📁 Project Structure

```
multi-vision-caption-system/
├── backend/
│   ├── app.py                      # Main Flask application
│   ├── modules/
│   │   ├── image_caption.py        # Image captioning module
│   │   ├── video_caption.py        # Video captioning module
│   │   ├── surveillance_caption.py # Surveillance module
│   │   └── medical_caption.py      # Medical captioning module
│   ├── utils/
│   │   ├── logger.py               # Logging utilities
│   │   └── metrics.py              # Evaluation metrics
│   ├── train_image_caption.py      # Training script
│   └── evaluate_models.py          # Model comparison script
├── frontend/
│   ├── src/
│   │   ├── components/             # React components
│   │   ├── App.js                  # Main app component
│   │   └── index.js                # Entry point
│   └── package.json
├── data/
│   └── medical_corpus.json         # Medical report corpus
├── logs/                           # Logs and metrics
├── models/                         # Model checkpoints
├── uploads/                        # Temporary uploads
├── outputs/                        # Generated outputs
├── requirements.txt                # Python dependencies
└── README.md
```

## 🚀 Installation

### Prerequisites
- Python 3.9+
- Node.js 16+
- CUDA-capable GPU (RTX 3050 or better recommended)
- 16GB+ RAM

### Backend Setup

```bash
# Navigate to project directory
cd multi-vision-caption-system

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Download NLTK data (for evaluation)
python -c "import nltk; nltk.download('punkt'); nltk.download('wordnet')"
```

### Frontend Setup

```bash
# Navigate to frontend directory
cd frontend

# Install dependencies
npm install

# Return to root
cd ..
```

## 🎮 Usage

### Starting the Backend

```bash
# Activate virtual environment
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Start Flask server
cd backend
python app.py
```

The backend will start on `http://localhost:5000`

### Starting the Frontend

```bash
# In a new terminal
cd frontend

# Start React development server
npm start
```

The frontend will open at `http://localhost:3000`

## 📊 Training

### Fine-tune Image Captioning Model

```bash
cd backend

# Train on Flickr30k
python train_image_caption.py --mode train --epochs 3 --batch_size 8 --train_samples 1000

# Evaluate trained model
python train_image_caption.py --mode evaluate --test_samples 50
```

### Model Comparison

```bash
# Compare CNN-LSTM, BLIP, and BLIP+Flan-T5+LoRA
python evaluate_models.py --num_samples 10
```

Results will be saved to `logs/model_comparison_summary.csv`

## 🔧 API Endpoints

### Image Captioning
```
POST /image-caption
Body: FormData with 'image' file and 'style' (optional)
Response: { base_caption, variants[], inference_time }
```

### Video Captioning
```
POST /video-caption
Body: FormData with 'video' file
Response: { caption, num_frames, inference_time }
```

### Surveillance Captioning
```
POST /surveillance-caption
Body: FormData with 'video' file
Response: { events[], srt_content, srt_file }
```

### Medical Captioning
```
POST /medical-caption
Body: FormData with 'image' file
Response: { captions[], num_retrieved, inference_time }
```

### Text-to-Speech
```
POST /tts
Body: { text: "caption text" }
Response: Audio file (MP3)
```

## 📈 Evaluation Metrics

The system tracks the following metrics:

- **BLEU**: Bilingual Evaluation Understudy Score
- **ROUGE-L**: Longest Common Subsequence F1 Score
- **CIDEr**: Consensus-based Image Description Evaluation
- **Inference Latency**: Time per image/video (seconds)

Metrics are logged to `logs/metrics.csv` and can be viewed via the `/metrics` endpoint.

## 🎨 Features

### Image Captioning Module
- ✅ BLIP visual encoder (frozen)
- ✅ Flan-T5 language decoder
- ✅ LoRA fine-tuning on Flickr30k
- ✅ 5 stylistic variants (Descriptive, Poetic, Dramatic, Concise, Technical)
- ✅ Text-to-Speech playback

### Video Captioning Module
- ✅ Frame extraction at 2 fps
- ✅ Vid2Seq-based summarization
- ✅ Concise video summaries

### Surveillance Captioning Module
- ✅ PySceneDetect for scene segmentation
- ✅ Timestamped event captions
- ✅ JSON and SRT output formats
- ✅ Timeline visualization

### Medical Image Captioning Module
- ✅ MedCLIP embeddings
- ✅ FAISS similarity search
- ✅ Top-5 retrieval with confidence scores
- ✅ Radiology report corpus

## 🔬 Model Details

### BLIP (Salesforce)
- **Model**: `Salesforce/blip-image-captioning-base`
- **Purpose**: Visual feature extraction
- **Parameters**: Encoder frozen during fine-tuning

### Flan-T5 (Google)
- **Model**: `google/flan-t5-base`
- **Purpose**: Language generation
- **Optimization**: LoRA (r=16, alpha=32)

### CLIP (OpenAI)
- **Model**: `openai/clip-vit-base-patch32`
- **Purpose**: Medical image embeddings (MedCLIP proxy)

## 📝 Dataset Information

### Flickr30k
- **Purpose**: Image captioning training
- **Source**: Hugging Face `nlphuji/flickr30k`
- **Size**: ~30,000 images with 5 captions each

### Medical Corpus
- **Purpose**: Medical caption retrieval
- **Source**: Custom radiology reports (IU X-Ray dataset compatible)
- **Location**: `data/medical_corpus.json`

## 🎯 Performance Benchmarks

Expected performance on RTX 3050 (4GB VRAM):

| Module | Inference Time | Memory Usage |
|--------|---------------|--------------|
| Image Captioning | ~0.5s | ~2GB |
| Video Captioning | ~2-5s | ~3GB |
| Surveillance | ~3-8s | ~3GB |
| Medical Retrieval | ~0.2s | ~1GB |

## 🐛 Troubleshooting

### CUDA Out of Memory
- Reduce batch size in training
- Use CPU mode: Set `CUDA_VISIBLE_DEVICES=-1`

### Model Download Issues
- Models auto-download from Hugging Face
- Ensure stable internet connection
- Check `~/.cache/huggingface/` for cached models

### Frontend CORS Issues
- Ensure backend is running on port 5000
- Check Flask CORS configuration in `app.py`

## 📚 References

- **BLIP**: Li et al. "BLIP: Bootstrapping Language-Image Pre-training" (2022)
- **Flan-T5**: Chung et al. "Scaling Instruction-Finetuned Language Models" (2022)
- **LoRA**: Hu et al. "LoRA: Low-Rank Adaptation of Large Language Models" (2021)
- **Vid2Seq**: Yang et al. "Vid2Seq: Large-Scale Pretraining of a Visual Language Model" (2023)

## 👥 Contributors

Final Year Engineering Capstone Project

## 📄 License

This project is for academic and research purposes.

## 🙏 Acknowledgments

- Hugging Face for model hosting
- Salesforce for BLIP
- Google for Flan-T5
- OpenAI for CLIP

---

**Note**: This is a complete, modular system designed for academic demonstration. For production deployment, additional security, error handling, and optimization may be required.
