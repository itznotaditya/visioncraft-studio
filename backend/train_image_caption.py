"""
Training script for Image Captioning Module
Fine-tunes BLIP + Flan-T5 + LoRA on Flickr30k dataset
"""

import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer
from modules.image_caption import ImageCaptioner
from utils.logger import setup_logger
from utils.metrics import EvaluationMetrics
import os
from tqdm import tqdm
import json

logger = setup_logger('train', 'logs/training.log')


class Flickr30kDataset(Dataset):
    """
    Flickr30k dataset for image captioning
    """
    
    def __init__(self, split='train', max_samples=None):
        """
        Initialize dataset
        
        Args:
            split: 'train', 'validation', or 'test'
            max_samples: Maximum number of samples to load
        """
        logger.info(f"Loading Flickr30k {split} dataset...")
        
        # Load dataset from Hugging Face
        try:
            self.dataset = load_dataset("nlphuji/flickr30k", split=split)
            
            if max_samples:
                self.dataset = self.dataset.select(range(min(max_samples, len(self.dataset))))
            
            logger.info(f"Loaded {len(self.dataset)} samples")
            
        except Exception as e:
            logger.error(f"Error loading dataset: {e}")
            logger.info("Creating dummy dataset for testing")
            self.dataset = self._create_dummy_dataset(split, max_samples or 100)
        
        self.tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
    
    def _create_dummy_dataset(self, split, num_samples):
        """Create dummy dataset for testing"""
        dummy_data = []
        
        captions = [
            "A person walking on the street",
            "A dog playing in the park",
            "Children playing soccer",
            "A beautiful sunset over the ocean",
            "A cat sitting on a windowsill"
        ]
        
        for i in range(num_samples):
            dummy_data.append({
                'caption': captions[i % len(captions)],
                'image_path': f'dummy_image_{i}.jpg'
            })
        
        return dummy_data
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        item = self.dataset[idx]
        
        # Get caption (Flickr30k has multiple captions per image)
        if isinstance(item, dict) and 'caption' in item:
            caption = item['caption']
            if isinstance(caption, list):
                caption = caption[0]  # Use first caption
        else:
            caption = "A photo"
        
        # Tokenize caption
        inputs = self.tokenizer(
            f"Describe this image: {caption}",
            max_length=512,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        labels = self.tokenizer(
            caption,
            max_length=100,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': inputs['input_ids'].squeeze(),
            'attention_mask': inputs['attention_mask'].squeeze(),
            'labels': labels['input_ids'].squeeze()
        }


def train_model(
    epochs=3,
    batch_size=8,
    learning_rate=1e-4,
    max_train_samples=1000,
    max_val_samples=200
):
    """
    Train the image captioning model
    
    Args:
        epochs: Number of training epochs
        batch_size: Batch size
        learning_rate: Learning rate
        max_train_samples: Maximum training samples
        max_val_samples: Maximum validation samples
    """
    logger.info("Starting training process...")
    
    # Create datasets
    train_dataset = Flickr30kDataset('train', max_train_samples)
    val_dataset = Flickr30kDataset('validation', max_val_samples)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0  # Set to 0 for Windows compatibility
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )
    
    # Initialize model
    captioner = ImageCaptioner()
    
    # Train
    captioner.fine_tune(
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        epochs=epochs,
        learning_rate=learning_rate
    )
    
    logger.info("Training completed!")


def evaluate_model(test_samples=50):
    """
    Evaluate the trained model
    
    Args:
        test_samples: Number of test samples to evaluate
    """
    logger.info("Starting evaluation...")
    
    # Load test dataset
    test_dataset = Flickr30kDataset('test', test_samples)
    
    # Initialize model and metrics
    captioner = ImageCaptioner()
    evaluator = EvaluationMetrics()
    
    results = []
    
    for i in tqdm(range(min(test_samples, len(test_dataset))), desc="Evaluating"):
        item = test_dataset.dataset[i]
        
        # Skip if no image path
        if 'image_path' not in item:
            continue
        
        # Generate caption
        try:
            result = captioner.generate_captions(item['image_path'])
            generated_caption = result['base_caption']
            
            # Get reference caption
            reference = item['caption']
            if isinstance(reference, list):
                reference = reference[0]
            
            # Calculate metrics
            metrics = evaluator.evaluate_caption(reference, generated_caption)
            
            results.append({
                'image': item['image_path'],
                'reference': reference,
                'generated': generated_caption,
                'bleu': metrics['bleu'],
                'rouge_l': metrics['rouge_l'],
                'cider': metrics['cider']
            })
            
        except Exception as e:
            logger.error(f"Error evaluating sample {i}: {e}")
            continue
    
    # Calculate average metrics
    avg_bleu = sum(r['bleu'] for r in results if r['bleu']) / len(results)
    avg_rouge = sum(r['rouge_l'] for r in results if r['rouge_l']) / len(results)
    
    logger.info(f"Evaluation Results:")
    logger.info(f"  Average BLEU: {avg_bleu:.4f}")
    logger.info(f"  Average ROUGE-L: {avg_rouge:.4f}")
    
    # Save results
    with open('logs/evaluation_results.json', 'w') as f:
        json.dump({
            'average_metrics': {
                'bleu': avg_bleu,
                'rouge_l': avg_rouge
            },
            'samples': results
        }, f, indent=2)
    
    logger.info("Evaluation completed! Results saved to logs/evaluation_results.json")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Train Image Captioning Model')
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'evaluate'],
                       help='Mode: train or evaluate')
    parser.add_argument('--epochs', type=int, default=3, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--train_samples', type=int, default=1000, help='Max training samples')
    parser.add_argument('--val_samples', type=int, default=200, help='Max validation samples')
    parser.add_argument('--test_samples', type=int, default=50, help='Test samples for evaluation')
    
    args = parser.parse_args()
    
    if args.mode == 'train':
        train_model(
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            max_train_samples=args.train_samples,
            max_val_samples=args.val_samples
        )
    else:
        evaluate_model(test_samples=args.test_samples)
