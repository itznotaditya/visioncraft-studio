"""
Medical Image Captioning Module
Uses MedCLIP for embedding-based caption retrieval
Builds corpus from radiology reports and retrieves similar captions using FAISS
"""

import torch
from transformers import AutoModel, AutoTokenizer, CLIPProcessor, CLIPModel
from PIL import Image
import numpy as np
import faiss
import os
import time
import logging
import json
import pickle

logger = logging.getLogger('main')


class MedicalCaptioner:
    """
    Medical image captioning using embedding-based retrieval
    Uses MedCLIP for embeddings and FAISS for similarity search
    """
    
    def __init__(self, corpus_path='data/medical_corpus.json'):
        """
        Initialize the medical captioning model
        
        Args:
            corpus_path: Path to medical report corpus
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Medical Captioner using device: {self.device}")
        
        self.corpus_path = corpus_path
        
        # Load MedCLIP model (using CLIP as proxy since MedCLIP requires specific setup)
        logger.info("Loading medical image encoder...")
        try:
            # Try to load CLIP model as proxy for MedCLIP
            self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
            self.model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(self.device)
            logger.info("Using CLIP model (MedCLIP proxy)")
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
        
        # Load or create medical corpus
        self.corpus = self._load_corpus()
        
        # Build FAISS index
        self.index = self._build_faiss_index()
        
        logger.info("Medical Captioner initialized successfully")
    
    def _load_corpus(self):
        """
        Load medical report corpus
        
        Returns:
            List of report sentences
        """
        if os.path.exists(self.corpus_path):
            logger.info(f"Loading corpus from {self.corpus_path}")
            with open(self.corpus_path, 'r', encoding='utf-8') as f:
                corpus = json.load(f)
        else:
            logger.info("Creating default medical corpus")
            # Default corpus with common radiology findings
            corpus = [
                "No acute cardiopulmonary abnormality detected.",
                "Clear lungs with no evidence of consolidation or effusion.",
                "Heart size is within normal limits.",
                "No pneumothorax or pleural effusion identified.",
                "Mild cardiomegaly with clear lung fields.",
                "Bilateral lower lobe infiltrates consistent with pneumonia.",
                "Small right pleural effusion noted.",
                "Enlarged cardiac silhouette suggesting cardiomegaly.",
                "No focal consolidation or pneumothorax.",
                "Chronic changes with hyperinflation of lungs.",
                "Normal chest radiograph with clear lung fields.",
                "Pulmonary edema with bilateral infiltrates.",
                "Right upper lobe opacity concerning for mass.",
                "Left lower lobe atelectasis present.",
                "Mediastinal widening noted, further evaluation recommended.",
                "No acute osseous abnormality.",
                "Calcified granulomas in bilateral lung fields.",
                "Prominent interstitial markings bilaterally.",
                "Blunting of costophrenic angles bilaterally.",
                "Elevated right hemidiaphragm.",
                "Normal cardiac and mediastinal contours.",
                "Patchy airspace opacities in the right lung.",
                "Diffuse reticular pattern throughout both lungs.",
                "Hilar lymphadenopathy present.",
                "No significant interval change from prior study.",
                "Fracture of the right 5th rib noted.",
                "Subcutaneous emphysema in the chest wall.",
                "Pneumomediastinum identified.",
                "Bilateral pleural thickening observed.",
                "Lung volumes are low with basilar atelectasis."
            ]
            
            # Save default corpus
            os.makedirs(os.path.dirname(self.corpus_path), exist_ok=True)
            with open(self.corpus_path, 'w', encoding='utf-8') as f:
                json.dump(corpus, f, indent=2)
        
        logger.info(f"Loaded corpus with {len(corpus)} sentences")
        return corpus
    
    def _build_faiss_index(self):
        """
        Build FAISS index for corpus embeddings
        
        Returns:
            FAISS index
        """
        index_path = self.corpus_path.replace('.json', '_index.faiss')
        embeddings_path = self.corpus_path.replace('.json', '_embeddings.pkl')
        
        if os.path.exists(index_path) and os.path.exists(embeddings_path):
            logger.info(f"Loading FAISS index from {index_path}")
            index = faiss.read_index(index_path)
            with open(embeddings_path, 'rb') as f:
                self.corpus_embeddings = pickle.load(f)
        else:
            logger.info("Building FAISS index from corpus")
            
            # Generate embeddings for corpus
            embeddings = []
            
            for sentence in self.corpus:
                inputs = self.processor(
                    text=sentence,
                    return_tensors="pt",
                    padding=True,
                    truncation=True
                ).to(self.device)
                
                with torch.no_grad():
                    text_features = self.model.get_text_features(**inputs)
                    # Normalize embeddings
                    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
                
                embeddings.append(text_features.cpu().numpy()[0])
            
            self.corpus_embeddings = np.array(embeddings).astype('float32')
            
            # Build FAISS index
            dimension = self.corpus_embeddings.shape[1]
            index = faiss.IndexFlatIP(dimension)  # Inner product (cosine similarity)
            index.add(self.corpus_embeddings)
            
            # Save index and embeddings
            faiss.write_index(index, index_path)
            with open(embeddings_path, 'wb') as f:
                pickle.dump(self.corpus_embeddings, f)
            
            logger.info(f"FAISS index built with {len(self.corpus)} entries")
        
        return index
    
    def get_image_embedding(self, image_path):
        """
        Generate embedding for medical image
        
        Args:
            image_path: Path to medical image
            
        Returns:
            Image embedding vector
        """
        image = Image.open(image_path).convert('RGB')
        
        inputs = self.processor(
            images=image,
            return_tensors="pt"
        ).to(self.device)
        
        with torch.no_grad():
            image_features = self.model.get_image_features(**inputs)
            # Normalize embedding
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        
        return image_features.cpu().numpy()[0]
    
    def retrieve_captions(self, image_path, top_k=5):
        """
        Retrieve top-k similar captions for medical image
        
        Args:
            image_path: Path to medical image
            top_k: Number of captions to retrieve
            
        Returns:
            Dictionary with retrieved captions and metadata
        """
        start_time = time.time()
        
        # Get image embedding
        image_embedding = self.get_image_embedding(image_path)
        image_embedding = image_embedding.reshape(1, -1).astype('float32')
        
        # Search FAISS index
        similarities, indices = self.index.search(image_embedding, top_k)
        
        # Retrieve captions
        retrieved_captions = []
        
        for i, (idx, score) in enumerate(zip(indices[0], similarities[0])):
            retrieved_captions.append({
                'rank': i + 1,
                'caption': self.corpus[idx],
                'similarity_score': float(score),
                'confidence': float(score * 100)  # Convert to percentage
            })
        
        inference_time = time.time() - start_time
        
        result = {
            'captions': retrieved_captions,
            'num_retrieved': len(retrieved_captions),
            'inference_time': inference_time,
            'device': str(self.device)
        }
        
        logger.info(f"Retrieved {top_k} captions in {inference_time:.2f}s")
        logger.info(f"Top caption: {retrieved_captions[0]['caption']} (score: {retrieved_captions[0]['similarity_score']:.3f})")
        
        return result
    
    def add_to_corpus(self, new_sentences):
        """
        Add new sentences to corpus and rebuild index
        
        Args:
            new_sentences: List of new report sentences
        """
        logger.info(f"Adding {len(new_sentences)} sentences to corpus")
        
        self.corpus.extend(new_sentences)
        
        # Save updated corpus
        with open(self.corpus_path, 'w', encoding='utf-8') as f:
            json.dump(self.corpus, f, indent=2)
        
        # Rebuild FAISS index
        self.index = self._build_faiss_index()
        
        logger.info(f"Corpus updated. Total sentences: {len(self.corpus)}")
