"""
Metrics logging and evaluation utilities
Tracks BLEU, ROUGE-L, CIDEr scores and inference latency
"""

import os
import csv
import json
from datetime import datetime
import logging
from collections import defaultdict

logger = logging.getLogger('main')


class MetricsLogger:
    """
    Logger for evaluation metrics
    Tracks performance across all captioning modules
    """
    
    def __init__(self, csv_path='logs/metrics.csv'):
        """
        Initialize metrics logger
        
        Args:
            csv_path: Path to CSV file for storing metrics
        """
        self.csv_path = csv_path
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        
        # Initialize CSV if it doesn't exist
        if not os.path.exists(csv_path):
            with open(csv_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([
                    'timestamp', 'module', 'filename', 'caption',
                    'inference_time', 'bleu_score', 'rouge_l', 'cider_score',
                    'num_frames', 'num_events', 'num_retrieved'
                ])
    
    def log_image_metrics(self, filename, base_caption, inference_time,
                         bleu_score=None, rouge_l=None, cider_score=None):
        """
        Log metrics for image captioning
        
        Args:
            filename: Image filename
            base_caption: Generated caption
            inference_time: Time taken for inference
            bleu_score: BLEU score (optional)
            rouge_l: ROUGE-L score (optional)
            cider_score: CIDEr score (optional)
        """
        with open(self.csv_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                datetime.now().isoformat(),
                'image',
                filename,
                base_caption,
                f"{inference_time:.3f}",
                bleu_score or '',
                rouge_l or '',
                cider_score or '',
                '', '', ''
            ])
        
        logger.info(f"Logged image metrics: {filename} ({inference_time:.3f}s)")
    
    def log_video_metrics(self, filename, caption, inference_time, num_frames):
        """
        Log metrics for video captioning
        
        Args:
            filename: Video filename
            caption: Generated caption
            inference_time: Time taken for inference
            num_frames: Number of frames processed
        """
        with open(self.csv_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                datetime.now().isoformat(),
                'video',
                filename,
                caption,
                f"{inference_time:.3f}",
                '', '', '',
                num_frames,
                '', ''
            ])
        
        logger.info(f"Logged video metrics: {filename} ({inference_time:.3f}s, {num_frames} frames)")
    
    def log_surveillance_metrics(self, filename, num_events, inference_time):
        """
        Log metrics for surveillance captioning
        
        Args:
            filename: Video filename
            num_events: Number of events detected
            inference_time: Time taken for inference
        """
        with open(self.csv_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                datetime.now().isoformat(),
                'surveillance',
                filename,
                f"{num_events} events detected",
                f"{inference_time:.3f}",
                '', '', '', '',
                num_events,
                ''
            ])
        
        logger.info(f"Logged surveillance metrics: {filename} ({num_events} events, {inference_time:.3f}s)")
    
    def log_medical_metrics(self, filename, num_retrieved, inference_time):
        """
        Log metrics for medical captioning
        
        Args:
            filename: Image filename
            num_retrieved: Number of captions retrieved
            inference_time: Time taken for inference
        """
        with open(self.csv_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                datetime.now().isoformat(),
                'medical',
                filename,
                f"{num_retrieved} captions retrieved",
                f"{inference_time:.3f}",
                '', '', '', '', '',
                num_retrieved
            ])
        
        logger.info(f"Logged medical metrics: {filename} ({num_retrieved} retrieved, {inference_time:.3f}s)")
    
    def get_summary(self):
        """
        Get summary statistics from logged metrics
        
        Returns:
            Dictionary with summary statistics
        """
        if not os.path.exists(self.csv_path):
            return {'error': 'No metrics logged yet'}
        
        stats = defaultdict(lambda: {
            'count': 0,
            'total_time': 0,
            'avg_time': 0
        })
        
        with open(self.csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            
            for row in reader:
                module = row['module']
                stats[module]['count'] += 1
                
                try:
                    inference_time = float(row['inference_time'])
                    stats[module]['total_time'] += inference_time
                except:
                    pass
        
        # Calculate averages
        for module in stats:
            if stats[module]['count'] > 0:
                stats[module]['avg_time'] = stats[module]['total_time'] / stats[module]['count']
        
        return dict(stats)


class EvaluationMetrics:
    """
    Calculate evaluation metrics (BLEU, ROUGE-L, CIDEr)
    """
    
    def __init__(self):
        """Initialize evaluation metrics calculator"""
        try:
            from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
            from rouge_score import rouge_scorer
            self.bleu_available = True
            self.rouge_available = True
            self.smoothing = SmoothingFunction().method1
            self.rouge_scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
        except ImportError as e:
            logger.warning(f"Some metrics libraries not available: {e}")
            self.bleu_available = False
            self.rouge_available = False
    
    def calculate_bleu(self, reference, hypothesis):
        """
        Calculate BLEU score
        
        Args:
            reference: Reference caption (string)
            hypothesis: Generated caption (string)
            
        Returns:
            BLEU score (float)
        """
        if not self.bleu_available:
            return None
        
        from nltk.translate.bleu_score import sentence_bleu
        
        reference_tokens = [reference.lower().split()]
        hypothesis_tokens = hypothesis.lower().split()
        
        score = sentence_bleu(
            reference_tokens,
            hypothesis_tokens,
            smoothing_function=self.smoothing
        )
        
        return score
    
    def calculate_rouge_l(self, reference, hypothesis):
        """
        Calculate ROUGE-L score
        
        Args:
            reference: Reference caption (string)
            hypothesis: Generated caption (string)
            
        Returns:
            ROUGE-L F1 score (float)
        """
        if not self.rouge_available:
            return None
        
        scores = self.rouge_scorer.score(reference, hypothesis)
        return scores['rougeL'].fmeasure
    
    def calculate_cider(self, references, hypothesis):
        """
        Calculate CIDEr score
        Note: CIDEr requires pycocoevalcap which may not be installed
        
        Args:
            references: List of reference captions
            hypothesis: Generated caption
            
        Returns:
            CIDEr score (float) or None
        """
        try:
            from pycocoevalcap.cider.cider import Cider
            
            # Format for CIDEr scorer
            gts = {0: references}
            res = {0: [hypothesis]}
            
            scorer = Cider()
            score, _ = scorer.compute_score(gts, res)
            
            return score
        except ImportError:
            logger.warning("CIDEr calculation requires pycocoevalcap")
            return None
    
    def evaluate_caption(self, reference, hypothesis):
        """
        Calculate all metrics for a caption
        
        Args:
            reference: Reference caption or list of references
            hypothesis: Generated caption
            
        Returns:
            Dictionary with all metric scores
        """
        if isinstance(reference, str):
            references = [reference]
        else:
            references = reference
        
        metrics = {
            'bleu': self.calculate_bleu(references[0], hypothesis),
            'rouge_l': self.calculate_rouge_l(references[0], hypothesis),
            'cider': self.calculate_cider(references, hypothesis)
        }
        
        return metrics
