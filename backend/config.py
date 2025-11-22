"""
Configuration file for the Multi Vision-Language Captioning System
"""

import os
from pathlib import Path

# Base directories
BASE_DIR = Path(__file__).parent
PROJECT_ROOT = BASE_DIR.parent

# Upload and output directories
UPLOAD_FOLDER = PROJECT_ROOT / 'uploads'
OUTPUT_FOLDER = PROJECT_ROOT / 'outputs'
MODELS_FOLDER = PROJECT_ROOT / 'models'
DATA_FOLDER = PROJECT_ROOT / 'data'
LOGS_FOLDER = PROJECT_ROOT / 'logs'

# Create directories if they don't exist
for folder in [UPLOAD_FOLDER, OUTPUT_FOLDER, MODELS_FOLDER, DATA_FOLDER, LOGS_FOLDER]:
    folder.mkdir(parents=True, exist_ok=True)

# File upload settings
MAX_FILE_SIZE = 100 * 1024 * 1024  # 100MB
ALLOWED_IMAGE_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'webp', 'tiff'}
ALLOWED_VIDEO_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'webm'}

# Model configurations
MODEL_CONFIGS = {
    'image_caption': {
        'blip_model': 'Salesforce/blip-image-captioning-base',
        't5_model': 'google/flan-t5-base',
        'lora_r': 16,
        'lora_alpha': 32,
        'lora_dropout': 0.05,
        'max_caption_length': 100
    },
    'video_caption': {
        'model': 'Salesforce/blip2-opt-2.7b',
        'fps': 2,  # Frames per second to extract
        'max_frames': 16
    },
    'surveillance': {
        'scene_threshold': 30.0,
        'min_scene_duration': 1.0  # seconds
    },
    'medical': {
        'clip_model': 'openai/clip-vit-base-patch32',
        'top_k': 5,
        'corpus_path': DATA_FOLDER / 'medical_corpus.json'
    }
}

# Training configurations
TRAINING_CONFIG = {
    'batch_size': 8,
    'learning_rate': 1e-4,
    'epochs': 3,
    'warmup_steps': 100,
    'gradient_accumulation_steps': 2,
    'max_grad_norm': 1.0,
    'save_steps': 500,
    'eval_steps': 100
}

# Evaluation configurations
EVAL_CONFIG = {
    'metrics': ['bleu', 'rouge_l', 'cider'],
    'num_beams': 4,
    'temperature': 0.7,
    'top_p': 0.9
}

# API configurations
API_CONFIG = {
    'host': '0.0.0.0',
    'port': 5000,
    'debug': True,
    'cors_origins': ['http://localhost:3000', 'http://127.0.0.1:3000']
}

# Logging configuration
LOGGING_CONFIG = {
    'version': 1,
    'disable_existing_loggers': False,
    'formatters': {
        'standard': {
            'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        },
    },
    'handlers': {
        'file': {
            'class': 'logging.FileHandler',
            'filename': LOGS_FOLDER / 'app.log',
            'formatter': 'standard',
            'level': 'INFO',
        },
        'console': {
            'class': 'logging.StreamHandler',
            'formatter': 'standard',
            'level': 'INFO',
        },
    },
    'root': {
        'handlers': ['file', 'console'],
        'level': 'INFO',
    },
}

# Device configuration
import torch
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
USE_FP16 = torch.cuda.is_available()  # Use mixed precision if GPU available

# Dataset paths (update these with actual dataset locations)
DATASET_PATHS = {
    'flickr30k': 'nlphuji/flickr30k',  # Hugging Face dataset
    'iu_xray': DATA_FOLDER / 'iu_xray',  # Local path
    'sample_videos': DATA_FOLDER / 'sample_videos'
}
