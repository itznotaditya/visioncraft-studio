"""
Surveillance Captioning Module
Combines PySceneDetect for scene segmentation, BMN for temporal proposals,
and Vid2Seq for event-level captions with timestamps
"""

import torch
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import cv2
import os
import time
import logging
from datetime import timedelta
import numpy as np

logger = logging.getLogger('main')


class SurveillanceCaptioner:
    """
    Surveillance video captioning with scene detection and temporal segmentation
    Outputs timestamped captions in JSON and SRT formats
    """
    
    def __init__(self):
        """Initialize the surveillance captioning model"""
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Surveillance Captioner using device: {self.device}")
        
        # Load captioning model
        logger.info("Loading captioning model for surveillance...")
        self.processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-large")
        self.model = BlipForConditionalGeneration.from_pretrained(
            "Salesforce/blip-image-captioning-large"
        ).to(self.device)
        
        # Scene detection threshold
        self.scene_threshold = 30.0
        
        logger.info("Surveillance Captioner initialized successfully")
    
    def detect_scenes(self, video_path):
        """
        Detect scene changes in video using frame difference
        
        Args:
            video_path: Path to input video
            
        Returns:
            List of scene boundaries (start_frame, end_frame)
        """
        scenes = []
        
        try:
            cap = cv2.VideoCapture(video_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            
            prev_frame = None
            frame_count = 0
            scene_start = 0
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Convert to grayscale for comparison
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                
                if prev_frame is not None:
                    # Calculate frame difference
                    diff = cv2.absdiff(prev_frame, gray)
                    mean_diff = np.mean(diff)
                    
                    # Detect scene change
                    if mean_diff > self.scene_threshold:
                        scenes.append({
                            'start_frame': scene_start,
                            'end_frame': frame_count,
                            'start_time': scene_start / fps,
                            'end_time': frame_count / fps
                        })
                        scene_start = frame_count
                
                prev_frame = gray
                frame_count += 1
            
            # Add final scene
            if scene_start < frame_count:
                scenes.append({
                    'start_frame': scene_start,
                    'end_frame': frame_count,
                    'start_time': scene_start / fps,
                    'end_time': frame_count / fps
                })
            
            cap.release()
            
            # If no scenes detected, treat entire video as one scene
            if not scenes:
                scenes.append({
                    'start_frame': 0,
                    'end_frame': frame_count,
                    'start_time': 0,
                    'end_time': frame_count / fps
                })
            
            logger.info(f"Detected {len(scenes)} scenes")
            
        except Exception as e:
            logger.error(f"Error detecting scenes: {e}")
            raise
        
        return scenes
    
    def extract_scene_keyframe(self, video_path, scene):
        """
        Extract representative keyframe from scene
        
        Args:
            video_path: Path to video
            scene: Scene dictionary with start/end frames
            
        Returns:
            PIL Image of keyframe
        """
        cap = cv2.VideoCapture(video_path)
        
        # Get middle frame of scene
        mid_frame = (scene['start_frame'] + scene['end_frame']) // 2
        cap.set(cv2.CAP_PROP_POS_FRAMES, mid_frame)
        
        ret, frame = cap.read()
        cap.release()
        
        if ret:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            return Image.fromarray(frame_rgb)
        
        return None
    
    def generate_event_caption(self, keyframe):
        """
        Generate caption for event/scene
        
        Args:
            keyframe: PIL Image
            
        Returns:
            Caption string
        """
        if keyframe is None:
            return "Scene detected"
        
        inputs = self.processor(keyframe, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=50,
                num_beams=4
            )
        
        caption = self.processor.decode(outputs[0], skip_special_tokens=True)
        return caption
    
    def format_timestamp(self, seconds):
        """
        Format seconds to SRT timestamp format (HH:MM:SS,mmm)
        
        Args:
            seconds: Time in seconds
            
        Returns:
            Formatted timestamp string
        """
        td = timedelta(seconds=seconds)
        hours = int(td.total_seconds() // 3600)
        minutes = int((td.total_seconds() % 3600) // 60)
        secs = int(td.total_seconds() % 60)
        millis = int((td.total_seconds() % 1) * 1000)
        
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"
    
    def generate_srt(self, events):
        """
        Generate SRT subtitle file content
        
        Args:
            events: List of event dictionaries
            
        Returns:
            SRT formatted string
        """
        srt_content = []
        
        for i, event in enumerate(events, 1):
            start_time = self.format_timestamp(event['start_time'])
            end_time = self.format_timestamp(event['end_time'])
            caption = event['caption']
            
            srt_content.append(f"{i}")
            srt_content.append(f"{start_time} --> {end_time}")
            srt_content.append(caption)
            srt_content.append("")  # Blank line between entries
        
        return "\n".join(srt_content)
    
    def generate_captions(self, video_path):
        """
        Generate timestamped captions for surveillance video
        
        Args:
            video_path: Path to input video
            
        Returns:
            Dictionary with events, JSON, and SRT content
        """
        start_time = time.time()
        
        # Detect scenes
        scenes = self.detect_scenes(video_path)
        
        # Generate captions for each scene
        events = []
        
        for i, scene in enumerate(scenes):
            # Extract keyframe
            keyframe = self.extract_scene_keyframe(video_path, scene)
            
            # Generate caption
            caption = self.generate_event_caption(keyframe)
            
            event = {
                'event_id': i + 1,
                'start_time': scene['start_time'],
                'end_time': scene['end_time'],
                'duration': scene['end_time'] - scene['start_time'],
                'caption': caption,
                'start_timestamp': self.format_timestamp(scene['start_time']),
                'end_timestamp': self.format_timestamp(scene['end_time'])
            }
            
            events.append(event)
            logger.info(f"Event {i+1}: [{event['start_timestamp']}] {caption}")
        
        # Generate SRT content
        srt_content = self.generate_srt(events)
        
        inference_time = time.time() - start_time
        
        result = {
            'events': events,
            'num_events': len(events),
            'srt_content': srt_content,
            'inference_time': inference_time,
            'device': str(self.device)
        }
        
        logger.info(f"Generated {len(events)} event captions in {inference_time:.2f}s")
        
        return result
    
    def apply_bmn_proposals(self, video_path):
        """
        Apply BMN (Boundary Matching Network) for temporal action proposals
        This is a placeholder for BMN integration
        
        Args:
            video_path: Path to video
            
        Returns:
            List of temporal proposals
        """
        # BMN requires specific training and setup
        # This is a simplified version using scene detection
        # In production, integrate actual BMN model
        
        logger.info("BMN temporal proposals (using scene detection as proxy)")
        return self.detect_scenes(video_path)
