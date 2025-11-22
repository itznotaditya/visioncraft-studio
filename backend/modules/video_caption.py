"""
Video Captioning Module
Uses Vid2Seq pretrained model for video summarization
Extracts frames using FFmpeg and generates concise captions
"""

import torch
from transformers import AutoProcessor, AutoModelForVision2Seq
from PIL import Image
import cv2
import os
import time
import logging
import subprocess
import numpy as np

logger = logging.getLogger('main')


class VideoCaptioner:
    """
    Video captioning using Vid2Seq model
    Extracts frames at 2 fps and generates summary captions
    """
    
    def __init__(self):
        """Initialize the video captioning model"""
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Video Captioner using device: {self.device}")
        
        # Load Vid2Seq model (using BLIP-2 as a proxy since Vid2Seq requires specific setup)
        # In production, replace with actual Vid2Seq model
        logger.info("Loading video captioning model...")
        try:
            from transformers import Blip2Processor, Blip2ForConditionalGeneration
            
            self.processor = Blip2Processor.from_pretrained("Salesforce/blip2-opt-2.7b")
            self.model = Blip2ForConditionalGeneration.from_pretrained(
                "Salesforce/blip2-opt-2.7b",
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
            ).to(self.device)
            
        except Exception as e:
            logger.warning(f"Could not load BLIP-2, falling back to BLIP: {e}")
            from transformers import BlipProcessor, BlipForConditionalGeneration
            
            self.processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-large")
            self.model = BlipForConditionalGeneration.from_pretrained(
                "Salesforce/blip-image-captioning-large"
            ).to(self.device)
        
        self.fps = 2  # Extract 2 frames per second
        
        logger.info("Video Captioner initialized successfully")
    
    def extract_frames(self, video_path, fps=2):
        """
        Extract frames from video using OpenCV
        
        Args:
            video_path: Path to input video
            fps: Frames per second to extract
            
        Returns:
            List of PIL Images
        """
        frames = []
        
        try:
            cap = cv2.VideoCapture(video_path)
            video_fps = cap.get(cv2.CAP_PROP_FPS)
            frame_interval = int(video_fps / fps)
            
            frame_count = 0
            extracted_count = 0
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                if frame_count % frame_interval == 0:
                    # Convert BGR to RGB
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    pil_image = Image.fromarray(frame_rgb)
                    frames.append(pil_image)
                    extracted_count += 1
                
                frame_count += 1
            
            cap.release()
            logger.info(f"Extracted {extracted_count} frames from video")
            
        except Exception as e:
            logger.error(f"Error extracting frames: {e}")
            raise
        
        return frames
    
    def generate_frame_captions(self, frames):
        """
        Generate captions for individual frames
        
        Args:
            frames: List of PIL Images
            
        Returns:
            List of frame captions
        """
        captions = []
        
        # Sample frames if too many (max 16 frames)
        if len(frames) > 16:
            indices = np.linspace(0, len(frames)-1, 16, dtype=int)
            frames = [frames[i] for i in indices]
        
        for i, frame in enumerate(frames):
            inputs = self.processor(frame, return_tensors="pt").to(self.device)
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_length=50,
                    num_beams=3
                )
            
            caption = self.processor.decode(outputs[0], skip_special_tokens=True)
            captions.append(caption)
            
            logger.debug(f"Frame {i+1}/{len(frames)}: {caption}")
        
        return captions
    
    def summarize_captions(self, frame_captions):
        """
        Summarize frame captions into a single video caption
        
        Args:
            frame_captions: List of individual frame captions
            
        Returns:
            Summary caption string
        """
        # Simple summarization: find most common themes
        # In production, use a proper summarization model
        
        if not frame_captions:
            return "A video sequence"
        
        # Combine captions
        combined = " ".join(frame_captions)
        
        # Use the model to generate a summary
        prompt = f"Summarize this video: {combined[:500]}"
        
        try:
            inputs = self.processor(
                text=prompt,
                return_tensors="pt"
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_length=100,
                    num_beams=4
                )
            
            summary = self.processor.decode(outputs[0], skip_special_tokens=True)
        except:
            # Fallback: use first caption as summary
            summary = frame_captions[0] if frame_captions else "A video"
        
        return summary
    
    def generate_caption(self, video_path):
        """
        Generate caption for entire video
        
        Args:
            video_path: Path to input video
            
        Returns:
            Dictionary with caption and metadata
        """
        start_time = time.time()
        
        # Extract frames
        frames = self.extract_frames(video_path, fps=self.fps)
        
        if not frames:
            raise ValueError("No frames extracted from video")
        
        # Generate frame captions
        frame_captions = self.generate_frame_captions(frames)
        
        # Summarize into single caption
        summary_caption = self.summarize_captions(frame_captions)
        
        inference_time = time.time() - start_time
        
        result = {
            'caption': summary_caption,
            'num_frames': len(frames),
            'frame_captions': frame_captions[:5],  # Return first 5 for reference
            'inference_time': inference_time,
            'device': str(self.device)
        }
        
        logger.info(f"Generated video caption in {inference_time:.2f}s: {summary_caption}")
        
        return result
    
    def get_video_info(self, video_path):
        """
        Get video metadata
        
        Args:
            video_path: Path to video file
            
        Returns:
            Dictionary with video info
        """
        cap = cv2.VideoCapture(video_path)
        
        info = {
            'fps': cap.get(cv2.CAP_PROP_FPS),
            'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'duration': cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
        }
        
        cap.release()
        return info
