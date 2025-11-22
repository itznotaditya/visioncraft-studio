"""
Model Evaluation Script
Compares CNN-LSTM, BLIP, and BLIP+Flan-T5+LoRA
Measures BLEU, ROUGE-L, CIDEr, and inference latency
"""

import torch
import time
import json
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from utils.metrics import EvaluationMetrics
from utils.logger import setup_logger
from modules.image_caption import ImageCaptioner

logger = setup_logger('evaluation', 'logs/evaluation.log')


class ModelComparison:
    """
    Compare different captioning models
    """
    
    def __init__(self):
        """Initialize evaluation framework"""
        self.metrics_calculator = EvaluationMetrics()
        self.results = {
            'cnn_lstm': [],
            'blip': [],
            'blip_flan_t5_lora': []
        }
    
    def evaluate_cnn_lstm(self, image_path, reference_caption):
        """
        Evaluate CNN-LSTM baseline (simulated)
        
        Args:
            image_path: Path to image
            reference_caption: Ground truth caption
            
        Returns:
            Dictionary with metrics
        """
        # Simulated CNN-LSTM results (placeholder)
        # In production, implement actual CNN-LSTM model
        start_time = time.time()
        
        # Simulated caption
        generated_caption = "a person standing in a field"
        
        inference_time = time.time() - start_time
        
        # Calculate metrics
        metrics = self.metrics_calculator.evaluate_caption(reference_caption, generated_caption)
        
        return {
            'model': 'CNN-LSTM',
            'generated_caption': generated_caption,
            'reference_caption': reference_caption,
            'bleu': metrics['bleu'],
            'rouge_l': metrics['rouge_l'],
            'cider': metrics['cider'],
            'inference_time': inference_time
        }
    
    def evaluate_blip(self, image_path, reference_caption):
        """
        Evaluate BLIP model
        
        Args:
            image_path: Path to image
            reference_caption: Ground truth caption
            
        Returns:
            Dictionary with metrics
        """
        from transformers import BlipProcessor, BlipForConditionalGeneration
        from PIL import Image
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load BLIP
        processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        model = BlipForConditionalGeneration.from_pretrained(
            "Salesforce/blip-image-captioning-base"
        ).to(device)
        
        # Generate caption
        start_time = time.time()
        
        image = Image.open(image_path).convert('RGB')
        inputs = processor(image, return_tensors="pt").to(device)
        
        with torch.no_grad():
            output = model.generate(**inputs, max_length=50)
        
        generated_caption = processor.decode(output[0], skip_special_tokens=True)
        
        inference_time = time.time() - start_time
        
        # Calculate metrics
        metrics = self.metrics_calculator.evaluate_caption(reference_caption, generated_caption)
        
        return {
            'model': 'BLIP',
            'generated_caption': generated_caption,
            'reference_caption': reference_caption,
            'bleu': metrics['bleu'],
            'rouge_l': metrics['rouge_l'],
            'cider': metrics['cider'],
            'inference_time': inference_time
        }
    
    def evaluate_blip_flan_t5_lora(self, image_path, reference_caption):
        """
        Evaluate BLIP + Flan-T5 + LoRA model
        
        Args:
            image_path: Path to image
            reference_caption: Ground truth caption
            
        Returns:
            Dictionary with metrics
        """
        captioner = ImageCaptioner()
        
        start_time = time.time()
        result = captioner.generate_captions(image_path)
        inference_time = time.time() - start_time
        
        generated_caption = result['base_caption']
        
        # Calculate metrics
        metrics = self.metrics_calculator.evaluate_caption(reference_caption, generated_caption)
        
        return {
            'model': 'BLIP+Flan-T5+LoRA',
            'generated_caption': generated_caption,
            'reference_caption': reference_caption,
            'bleu': metrics['bleu'],
            'rouge_l': metrics['rouge_l'],
            'cider': metrics['cider'],
            'inference_time': inference_time
        }
    
    def run_comparison(self, test_data):
        """
        Run comparison on test dataset
        
        Args:
            test_data: List of (image_path, reference_caption) tuples
        """
        logger.info(f"Starting model comparison on {len(test_data)} samples")
        
        all_results = []
        
        for image_path, reference_caption in tqdm(test_data, desc="Evaluating"):
            try:
                # Evaluate CNN-LSTM
                cnn_lstm_result = self.evaluate_cnn_lstm(image_path, reference_caption)
                all_results.append(cnn_lstm_result)
                
                # Evaluate BLIP
                blip_result = self.evaluate_blip(image_path, reference_caption)
                all_results.append(blip_result)
                
                # Evaluate BLIP+Flan-T5+LoRA
                blip_flan_t5_result = self.evaluate_blip_flan_t5_lora(image_path, reference_caption)
                all_results.append(blip_flan_t5_result)
                
            except Exception as e:
                logger.error(f"Error evaluating {image_path}: {e}")
                continue
        
        # Save results
        self.save_results(all_results)
        
        # Generate summary
        self.generate_summary(all_results)
    
    def save_results(self, results):
        """
        Save detailed results to CSV
        
        Args:
            results: List of result dictionaries
        """
        df = pd.DataFrame(results)
        output_path = 'logs/model_comparison_detailed.csv'
        df.to_csv(output_path, index=False)
        logger.info(f"Detailed results saved to {output_path}")
    
    def generate_summary(self, results):
        """
        Generate summary statistics
        
        Args:
            results: List of result dictionaries
        """
        df = pd.DataFrame(results)
        
        # Group by model
        summary = df.groupby('model').agg({
            'bleu': ['mean', 'std'],
            'rouge_l': ['mean', 'std'],
            'cider': ['mean', 'std'],
            'inference_time': ['mean', 'std']
        }).round(4)
        
        # Save summary
        summary_path = 'logs/model_comparison_summary.csv'
        summary.to_csv(summary_path)
        
        logger.info("\n" + "="*60)
        logger.info("MODEL COMPARISON SUMMARY")
        logger.info("="*60)
        logger.info("\n" + str(summary))
        logger.info("="*60)
        
        # Save as JSON for easy reading
        summary_dict = {}
        for model in df['model'].unique():
            model_data = df[df['model'] == model]
            summary_dict[model] = {
                'bleu': {
                    'mean': float(model_data['bleu'].mean()),
                    'std': float(model_data['bleu'].std())
                },
                'rouge_l': {
                    'mean': float(model_data['rouge_l'].mean()),
                    'std': float(model_data['rouge_l'].std())
                },
                'inference_time': {
                    'mean': float(model_data['inference_time'].mean()),
                    'std': float(model_data['inference_time'].std())
                }
            }
        
        with open('logs/model_comparison_summary.json', 'w') as f:
            json.dump(summary_dict, f, indent=2)
        
        logger.info(f"Summary saved to {summary_path}")


def create_sample_test_data():
    """
    Create sample test data for demonstration
    
    Returns:
        List of (image_path, reference_caption) tuples
    """
    # This is sample data - replace with actual test dataset
    test_data = [
        ('sample_images/image1.jpg', 'A dog playing in the park'),
        ('sample_images/image2.jpg', 'A person walking on the beach'),
        ('sample_images/image3.jpg', 'Children playing soccer in a field'),
    ]
    
    return test_data


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate and Compare Models')
    parser.add_argument('--test_data', type=str, help='Path to test data JSON file')
    parser.add_argument('--num_samples', type=int, default=10, help='Number of samples to evaluate')
    
    args = parser.parse_args()
    
    # Initialize comparison
    comparison = ModelComparison()
    
    # Load or create test data
    if args.test_data and Path(args.test_data).exists():
        with open(args.test_data, 'r') as f:
            test_data = json.load(f)
    else:
        logger.warning("No test data provided, using sample data")
        test_data = create_sample_test_data()
    
    # Limit samples
    test_data = test_data[:args.num_samples]
    
    # Run comparison
    comparison.run_comparison(test_data)
    
    logger.info("Evaluation completed!")
