"""
Image Captioning Module
Uses BLIP as visual encoder and Flan-T5 as language decoder
Applies LoRA for lightweight fine-tuning on Flickr30k
"""

import torch
from transformers import (
    BlipProcessor, 
    BlipForConditionalGeneration,
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)
from peft import LoraConfig, get_peft_model, PeftModel
from PIL import Image
import time
import os
import logging

logger = logging.getLogger('main')


class ImageCaptioner:
    """
    Image captioning using BLIP + Flan-T5 + LoRA
    Generates base captions and stylistic variants
    """
    
    def __init__(self, model_path='models/image_caption'):
        """
        Initialize the image captioning model
        
        Args:
            model_path: Path to save/load fine-tuned models
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Image Captioner using device: {self.device}")
        
        self.model_path = model_path
        os.makedirs(model_path, exist_ok=True)
        
        # Load BLIP for visual encoding
        logger.info("Loading BLIP model...")
        self.blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        self.blip_model = BlipForConditionalGeneration.from_pretrained(
            "Salesforce/blip-image-captioning-base"
        ).to(self.device)
        
        # Freeze BLIP encoder
        for param in self.blip_model.vision_model.parameters():
            param.requires_grad = False
        
        # Load Flan-T5 for language generation
        logger.info("Loading Flan-T5 model...")
        self.t5_tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
        self.t5_model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base").to(self.device)
        
        # Apply LoRA to Flan-T5
        self._apply_lora()
        
        # Style prompts for caption variants
        self.style_prompts = {
            'descriptive': "Describe this image in detail:",
            'poetic': "Write a poetic description of this image:",
            'dramatic': "Describe this image dramatically:",
            'concise': "Briefly describe this image:",
            'technical': "Provide a technical description of this image:"
        }
        
        logger.info("Image Captioner initialized successfully")
    
    def _apply_lora(self):
        """Apply LoRA (Low-Rank Adaptation) to Flan-T5"""
        logger.info("Applying LoRA to Flan-T5...")
        
        # Check if fine-tuned model exists
        lora_path = os.path.join(self.model_path, 'lora_flan_t5')
        
        if os.path.exists(lora_path):
            logger.info(f"Loading fine-tuned LoRA model from {lora_path}")
            self.t5_model = PeftModel.from_pretrained(self.t5_model, lora_path)
        else:
            logger.info("Creating new LoRA configuration")
            lora_config = LoraConfig(
                r=16,  # Rank
                lora_alpha=32,
                target_modules=["q", "v"],  # Apply to query and value matrices
                lora_dropout=0.05,
                bias="none",
                task_type="SEQ_2_SEQ_LM"
            )
            self.t5_model = get_peft_model(self.t5_model, lora_config)
            logger.info(f"LoRA applied. Trainable parameters: {self.t5_model.print_trainable_parameters()}")
    
    def generate_base_caption(self, image_path):
        """
        Generate base caption using BLIP
        
        Args:
            image_path: Path to input image
            
        Returns:
            Base caption string
        """
        image = Image.open(image_path).convert('RGB')
        
        # Process image with BLIP
        inputs = self.blip_processor(image, return_tensors="pt").to(self.device)
        
        # Generate caption
        with torch.no_grad():
            output = self.blip_model.generate(**inputs, max_length=50)
        
        caption = self.blip_processor.decode(output[0], skip_special_tokens=True)
        return caption
    
    def generate_stylistic_variants(self, base_caption, num_variants=5):
        """
        Generate stylistic caption variants using Flan-T5
        
        Args:
            base_caption: Base caption from BLIP
            num_variants: Number of variants to generate
            
        Returns:
            List of stylistic captions
        """
        variants = []
        styles = list(self.style_prompts.keys())[:num_variants]
        
        for style in styles:
            prompt = f"{self.style_prompts[style]} {base_caption}"
            
            inputs = self.t5_tokenizer(
                prompt,
                return_tensors="pt",
                max_length=512,
                truncation=True
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.t5_model.generate(
                    **inputs,
                    max_length=100,
                    num_beams=4,
                    temperature=0.7,
                    do_sample=True,
                    top_p=0.9
                )
            
            variant = self.t5_tokenizer.decode(outputs[0], skip_special_tokens=True)
            variants.append({
                'style': style,
                'caption': variant
            })
        
        return variants
    
    def generate_captions(self, image_path, selected_style='descriptive'):
        """
        Generate base caption and stylistic variants
        
        Args:
            image_path: Path to input image
            selected_style: Preferred style for primary variant
            
        Returns:
            Dictionary with base caption, variants, and metadata
        """
        start_time = time.time()
        
        # Generate base caption
        base_caption = self.generate_base_caption(image_path)
        
        # Generate stylistic variants
        variants = self.generate_stylistic_variants(base_caption)
        
        inference_time = time.time() - start_time
        
        result = {
            'base_caption': base_caption,
            'variants': variants,
            'selected_style': selected_style,
            'inference_time': inference_time,
            'device': str(self.device)
        }
        
        logger.info(f"Generated caption in {inference_time:.2f}s: {base_caption}")
        
        return result
    
    def fine_tune(self, train_dataloader, val_dataloader, epochs=3, learning_rate=1e-4):
        """
        Fine-tune the model on Flickr30k dataset
        
        Args:
            train_dataloader: Training data loader
            val_dataloader: Validation data loader
            epochs: Number of training epochs
            learning_rate: Learning rate
        """
        from torch.optim import AdamW
        from tqdm import tqdm
        
        logger.info("Starting fine-tuning...")
        
        optimizer = AdamW(self.t5_model.parameters(), lr=learning_rate)
        
        self.t5_model.train()
        
        for epoch in range(epochs):
            total_loss = 0
            progress_bar = tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{epochs}")
            
            for batch in progress_bar:
                # Move batch to device
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                # Forward pass
                outputs = self.t5_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                loss = outputs.loss
                total_loss += loss.item()
                
                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                progress_bar.set_postfix({'loss': loss.item()})
            
            avg_loss = total_loss / len(train_dataloader)
            logger.info(f"Epoch {epoch+1} - Average Loss: {avg_loss:.4f}")
            
            # Validation
            val_loss = self._validate(val_dataloader)
            logger.info(f"Epoch {epoch+1} - Validation Loss: {val_loss:.4f}")
        
        # Save fine-tuned model
        save_path = os.path.join(self.model_path, 'lora_flan_t5')
        self.t5_model.save_pretrained(save_path)
        logger.info(f"Model saved to {save_path}")
    
    def _validate(self, val_dataloader):
        """Validate the model"""
        self.t5_model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for batch in val_dataloader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.t5_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                total_loss += outputs.loss.item()
        
        self.t5_model.train()
        return total_loss / len(val_dataloader)
