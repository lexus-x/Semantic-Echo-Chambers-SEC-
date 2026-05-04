"""Inference script for Semantic Echo Chamber"""

import torch
import torch.nn as nn
import numpy as np
from src.sec_model import SemanticEchoChamber
from models.echo_library import EchoLibrary
import argparse
import os


class SECInference:
    """Inference wrapper for Semantic Echo Chamber"""
    
    def __init__(self, model_path: str, vocab_size: int = 10000):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load model
        self.model = SemanticEchoChamber(vocab_size=vocab_size)
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        # Initialize echo library
        self.echo_library = EchoLibrary()
        
        # Simple word-to-id mapping for demonstration
        self.word_to_id = {f'token_{i}': i for i in range(vocab_size)}
        self.id_to_word = {v: k for k, v in self.word_to_id.items()}
        
        # Special tokens
        self.pad_token_id = 0
        self.start_token_id = 1
        self.end_token_id = 2
    
    def encode_text(self, text: str) -> torch.Tensor:
        """Simple encoding for demonstration (in practice, use proper tokenizer)"""
        # For demo purposes, split by spaces and convert to IDs
        words = text.split()[:50]  # Limit length
        ids = [self.word_to_id.get(word, 0) for word in words]
        return torch.tensor(ids, dtype=torch.long).unsqueeze(0)
    
    def decode_ids(self, ids: torch.Tensor) -> str:
        """Decode IDs back to text"""
        tokens = []
        for idx in ids.squeeze().tolist():
            if idx == self.end_token_id:
                break
            if idx not in [self.pad_token_id, self.start_token_id]:
                tokens.append(self.id_to_word.get(idx, f'<unk_{idx}>'))
        return ' '.join(tokens)
    
    def generate_with_context(self, 
                            prompt: str, 
                            context_type: str = 'creative_writing',
                            max_length: int = 50,
                            temperature: float = 0.8) -> str:
        """Generate text with specific semantic context"""
        # Encode prompt
        prompt_ids = self.encode_text(prompt)
        
        # Get context vector from echo library
        pattern = self.echo_library.get_pattern(context_type)
        target_context = pattern['context_vector'].unsqueeze(0).to(self.device)
        
        # Generate
        with torch.no_grad():
            generated_ids = self.model.generate(
                prompt_ids.to(self.device),
                max_length=max_length,
                temperature=temperature,
                target_context=target_context
            )
        
        # Decode
        generated_text = self.decode_ids(generated_ids.cpu())
        return generated_text
    
    def semantic_steering_demo(self, base_prompt: str):
        """Demonstrate how different semantic contexts affect generation"""
        contexts = ['creative_writing', 'technical_explanation', 'conversation', 'emotional_support']
        
        print(f"Base prompt: {base_prompt}\n")
        print("Generated with different semantic contexts:\n")
        
        for ctx in contexts:
            result = self.generate_with_context(base_prompt, ctx, max_length=30)
            print(f"{ctx.upper()}:")
            print(f"  {result}")
            print()


def main():
    parser = argparse.ArgumentParser(description='Run SEC Inference')
    parser.add_argument('--model_path', type=str, required=True, help='Path to trained model')
    parser.add_argument('--prompt', type=str, default='The future of technology', help='Input prompt')
    parser.add_argument('--context_type', type=str, default='creative_writing', help='Context type')
    parser.add_argument('--max_length', type=int, default=50, help='Max generation length')
    parser.add_argument('--temperature', type=float, default=0.8, help='Generation temperature')
    
    args = parser.parse_args()
    
    # Initialize inference
    inferencer = SECInference(args.model_path)
    
    # Run basic generation
    print("Running semantic steering demonstration...\n")
    inferencer.semantic_steering_demo(args.prompt)
    
    # Specific generation
    print("\nSpecific generation:")
    result = inferencer.generate_with_context(
        args.prompt, 
        args.context_type, 
        args.max_length, 
        args.temperature
    )
    print(f"Prompt: {args.prompt}")
    print(f"Context: {args.context_type}")
    print(f"Generated: {result}")


if __name__ == "__main__":
    main()
