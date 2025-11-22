"""
Production runner for the Multi Vision-Language Captioning System
"""

import sys
import os

# Add backend directory to path
sys.path.insert(0, os.path.dirname(__file__))

from app import app, logger
from config import API_CONFIG

if __name__ == '__main__':
    logger.info("="*60)
    logger.info("Multi Vision-Language Captioning System")
    logger.info("="*60)
    logger.info(f"Starting server on {API_CONFIG['host']}:{API_CONFIG['port']}")
    logger.info("Available endpoints:")
    logger.info("  - POST /image-caption")
    logger.info("  - POST /video-caption")
    logger.info("  - POST /surveillance-caption")
    logger.info("  - POST /medical-caption")
    logger.info("  - POST /tts")
    logger.info("  - GET /health")
    logger.info("  - GET /metrics")
    logger.info("="*60)
    
    app.run(
        host=API_CONFIG['host'],
        port=API_CONFIG['port'],
        debug=API_CONFIG['debug'],
        threaded=True
    )
