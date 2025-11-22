"""
Multi Vision-Language Captioning System - Main Flask Application
Handles four independent captioning modules:
1. Image Captioning (BLIP + Flan-T5 + LoRA)
2. Video Captioning (Vid2Seq)
3. Surveillance Captioning (PySceneDetect + BMN + Vid2Seq)
4. Medical Image Captioning (MedCLIP + FAISS)
"""

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import os
import logging
from werkzeug.utils import secure_filename
import json
from datetime import datetime

# Import captioning modules
from modules.image_caption import ImageCaptioner
from modules.video_caption import VideoCaptioner
from modules.surveillance_caption import SurveillanceCaptioner
from modules.medical_caption import MedicalCaptioner
from utils.logger import setup_logger
from utils.metrics import MetricsLogger

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Configuration
UPLOAD_FOLDER = 'uploads'
OUTPUT_FOLDER = 'outputs'
ALLOWED_IMAGE_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'webp'}
ALLOWED_VIDEO_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv'}
MAX_FILE_SIZE = 100 * 1024 * 1024  # 100MB

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['OUTPUT_FOLDER'] = OUTPUT_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

# Create necessary directories
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs('logs', exist_ok=True)
os.makedirs('models', exist_ok=True)

# Setup logging
logger = setup_logger('main', 'logs/app.log')
metrics_logger = MetricsLogger('logs/metrics.csv')

# Initialize captioning modules
logger.info("Initializing captioning modules...")
image_captioner = ImageCaptioner()
video_captioner = VideoCaptioner()
surveillance_captioner = SurveillanceCaptioner()
medical_captioner = MedicalCaptioner()
logger.info("All modules initialized successfully")


def allowed_file(filename, allowed_extensions):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed_extensions


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'modules': {
            'image': 'ready',
            'video': 'ready',
            'surveillance': 'ready',
            'medical': 'ready'
        }
    })


@app.route('/image-caption', methods=['POST'])
def image_caption():
    """
    Image captioning endpoint
    Accepts: image file, style (optional)
    Returns: base caption + 5 stylistic variants
    """
    try:
        # Validate request
        if 'image' not in request.files:
            return jsonify({'error': 'No image file provided'}), 400
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': 'Empty filename'}), 400
        
        if not allowed_file(file.filename, ALLOWED_IMAGE_EXTENSIONS):
            return jsonify({'error': 'Invalid file type'}), 400
        
        # Get style parameter
        style = request.form.get('style', 'descriptive')
        
        # Save uploaded file
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        unique_filename = f"{timestamp}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        file.save(filepath)
        
        logger.info(f"Processing image: {unique_filename}, style: {style}")
        
        # Generate captions
        result = image_captioner.generate_captions(filepath, style)
        
        # Log metrics
        metrics_logger.log_image_metrics(
            filename=unique_filename,
            base_caption=result['base_caption'],
            inference_time=result['inference_time']
        )
        
        # Cleanup
        os.remove(filepath)
        
        return jsonify(result)
    
    except Exception as e:
        logger.error(f"Error in image captioning: {str(e)}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@app.route('/video-caption', methods=['POST'])
def video_caption():
    """
    Video captioning endpoint
    Accepts: video file
    Returns: concise video summary caption
    """
    try:
        # Validate request
        if 'video' not in request.files:
            return jsonify({'error': 'No video file provided'}), 400
        
        file = request.files['video']
        if file.filename == '':
            return jsonify({'error': 'Empty filename'}), 400
        
        if not allowed_file(file.filename, ALLOWED_VIDEO_EXTENSIONS):
            return jsonify({'error': 'Invalid file type'}), 400
        
        # Save uploaded file
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        unique_filename = f"{timestamp}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        file.save(filepath)
        
        logger.info(f"Processing video: {unique_filename}")
        
        # Generate caption
        result = video_captioner.generate_caption(filepath)
        
        # Log metrics
        metrics_logger.log_video_metrics(
            filename=unique_filename,
            caption=result['caption'],
            inference_time=result['inference_time'],
            num_frames=result['num_frames']
        )
        
        # Cleanup
        os.remove(filepath)
        
        return jsonify(result)
    
    except Exception as e:
        logger.error(f"Error in video captioning: {str(e)}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@app.route('/surveillance-caption', methods=['POST'])
def surveillance_caption():
    """
    Surveillance captioning endpoint
    Accepts: video file
    Returns: timestamped event captions in JSON and SRT formats
    """
    try:
        # Validate request
        if 'video' not in request.files:
            return jsonify({'error': 'No video file provided'}), 400
        
        file = request.files['video']
        if file.filename == '':
            return jsonify({'error': 'Empty filename'}), 400
        
        if not allowed_file(file.filename, ALLOWED_VIDEO_EXTENSIONS):
            return jsonify({'error': 'Invalid file type'}), 400
        
        # Save uploaded file
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        unique_filename = f"{timestamp}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        file.save(filepath)
        
        logger.info(f"Processing surveillance video: {unique_filename}")
        
        # Generate timestamped captions
        result = surveillance_captioner.generate_captions(filepath)
        
        # Save SRT file
        srt_filename = f"{timestamp}_{os.path.splitext(filename)[0]}.srt"
        srt_path = os.path.join(app.config['OUTPUT_FOLDER'], srt_filename)
        with open(srt_path, 'w', encoding='utf-8') as f:
            f.write(result['srt_content'])
        
        result['srt_file'] = srt_filename
        
        # Log metrics
        metrics_logger.log_surveillance_metrics(
            filename=unique_filename,
            num_events=len(result['events']),
            inference_time=result['inference_time']
        )
        
        # Cleanup
        os.remove(filepath)
        
        return jsonify(result)
    
    except Exception as e:
        logger.error(f"Error in surveillance captioning: {str(e)}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@app.route('/medical-caption', methods=['POST'])
def medical_caption():
    """
    Medical image captioning endpoint
    Accepts: medical image (X-ray)
    Returns: top-5 retrieved report sentences with similarity scores
    """
    try:
        # Validate request
        if 'image' not in request.files:
            return jsonify({'error': 'No image file provided'}), 400
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': 'Empty filename'}), 400
        
        if not allowed_file(file.filename, ALLOWED_IMAGE_EXTENSIONS):
            return jsonify({'error': 'Invalid file type'}), 400
        
        # Save uploaded file
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        unique_filename = f"{timestamp}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        file.save(filepath)
        
        logger.info(f"Processing medical image: {unique_filename}")
        
        # Retrieve captions
        result = medical_captioner.retrieve_captions(filepath)
        
        # Log metrics
        metrics_logger.log_medical_metrics(
            filename=unique_filename,
            num_retrieved=len(result['captions']),
            inference_time=result['inference_time']
        )
        
        # Cleanup
        os.remove(filepath)
        
        return jsonify(result)
    
    except Exception as e:
        logger.error(f"Error in medical captioning: {str(e)}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@app.route('/download/<filename>', methods=['GET'])
def download_file(filename):
    """Download generated files (e.g., SRT)"""
    try:
        filepath = os.path.join(app.config['OUTPUT_FOLDER'], filename)
        if os.path.exists(filepath):
            return send_file(filepath, as_attachment=True)
        else:
            return jsonify({'error': 'File not found'}), 404
    except Exception as e:
        logger.error(f"Error downloading file: {str(e)}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@app.route('/metrics', methods=['GET'])
def get_metrics():
    """Get evaluation metrics summary"""
    try:
        metrics = metrics_logger.get_summary()
        return jsonify(metrics)
    except Exception as e:
        logger.error(f"Error retrieving metrics: {str(e)}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@app.route('/tts', methods=['POST'])
def text_to_speech():
    """
    Text-to-speech endpoint
    Accepts: text
    Returns: audio file
    """
    try:
        data = request.get_json()
        text = data.get('text', '')
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
        
        from gtts import gTTS
        import io
        
        # Generate speech
        tts = gTTS(text=text, lang='en', slow=False)
        
        # Save to bytes
        audio_bytes = io.BytesIO()
        tts.write_to_fp(audio_bytes)
        audio_bytes.seek(0)
        
        return send_file(
            audio_bytes,
            mimetype='audio/mp3',
            as_attachment=True,
            download_name='caption_audio.mp3'
        )
    
    except Exception as e:
        logger.error(f"Error in TTS: {str(e)}", exc_info=True)
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    logger.info("Starting Multi Vision-Language Captioning System")
    app.run(host='0.0.0.0', port=5000, debug=True)
