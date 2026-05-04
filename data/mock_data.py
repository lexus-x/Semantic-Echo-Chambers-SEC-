"""Mock data generators for SEC training and testing"""

import torch
import numpy as np
from typing import List, Tuple, Dict
import random


class MockDataset:
    """Generate mock text data for training and evaluation"""
    
    def __init__(self, vocab_size: int = 10000, max_length: int = 128):
        self.vocab_size = vocab_size
        self.max_length = max_length
        self.special_tokens = {'pad': 0, 'start': 1, 'end': 2}
        
        # Create thematic word clusters for semantic consistency
        self.themes = {
            'technology': ['computer', 'algorithm', 'data', 'code', 'system', 'software', 'network', 'server'],
            'nature': ['forest', 'river', 'mountain', 'ocean', 'tree', 'animal', 'flower', 'sky'],
            'emotion': ['happy', 'sad', 'angry', 'excited', 'calm', 'worried', 'joyful', 'peaceful'],
            'education': ['student', 'teacher', 'school', 'learning', 'knowledge', 'book', 'study', 'lesson']
        }
        
        # Convert theme words to IDs (simple mapping)
        self.word_to_id = {}
        self.id_to_word = {}
        id_counter = len(self.special_tokens)
        
        for theme, words in self.themes.items():
            for word in words:
                self.word_to_id[word] = id_counter
                self.id_to_word[id_counter] = word
                id_counter += 1
    
    def generate_themed_sequence(self, theme: str, length: int) -> List[int]:
        """Generate a sequence focused on a specific theme"""
        if theme not in self.themes:
            raise ValueError(f"Unknown theme: {theme}")
        
        theme_words = self.themes[theme]
        sequence = []
        
        # Start with start token
        sequence.append(self.special_tokens['start'])
        
        for _ in range(length - 2):  # Leave space for start and end tokens
            # Mostly use theme words but occasionally add others for realism
            if random.random() < 0.8:
                word = random.choice(theme_words)
                sequence.append(self.word_to_id[word])
            else:
                # Random word from any theme
                all_words = [w for words in self.themes.values() for w in words]
                word = random.choice(all_words)
                sequence.append(self.word_to_id[word])
        
        # End with end token
        sequence.append(self.special_tokens['end'])
        
        return sequence[:self.max_length]
    
    def generate_batch(self, batch_size: int, theme: str = 'technology') -> torch.Tensor:
        """Generate a batch of themed sequences"""
        sequences = []
        for _ in range(batch_size):
            length = random.randint(32, self.max_length - 2)
            seq = self.generate_themed_sequence(theme, length)
            # Pad to max length
            seq.extend([self.special_tokens['pad']] * (self.max_length - len(seq)))
            sequences.append(seq)
        
        return torch.tensor(sequences, dtype=torch.long)
    
    def generate_semantic_targets(self, batch_size: int, theme: str = 'technology') -> torch.Tensor:
        """Generate semantic target vectors for steering"""
        # Create target vectors biased toward theme-specific concepts
        targets = []
        for _ in range(batch_size):
            target = torch.randn(512)
            
            # Amplify dimensions related to the theme
            if theme == 'technology':
                target[::50] *= 2.0  # Every 50th dimension gets extra weight
            elif theme == 'nature':
                target[1::50] *= 2.0
            elif theme == 'emotion':
                target[2::50] *= 2.0
            elif theme == 'education':
                target[3::50] *= 2.0
                
            targets.append(target)
        
        return torch.stack(targets)


def create_mock_dataloader(batch_size: int = 8, dataset_size: int = 100):
    """Create a mock dataloader for training"""
    dataset = MockDataset()
    
    class DataLoader:
        def __init__(self, batch_size, dataset_size, dataset):
            self.batch_size = batch_size
            self.dataset_size = dataset_size
            self.dataset = dataset
            self.current_idx = 0
            
        def __iter__(self):
            self.current_idx = 0
            return self
            
        def __next__(self):
            if self.current_idx >= self.dataset_size:
                raise StopIteration
                
            # Alternate between themes
            themes = ['technology', 'nature', 'emotion', 'education']
            current_theme = themes[self.current_idx % len(themes)]
            
            batch_inputs = self.dataset.generate_batch(self.batch_size, current_theme)
            batch_targets = self.dataset.generate_semantic_targets(self.batch_size, current_theme)
            
            self.current_idx += 1
            
            return {
                'input_ids': batch_inputs,
                'target_context': batch_targets,
                'theme': current_theme
            }
        
        def __len__(self):
            return self.dataset_size
    
    return DataLoader(batch_size, dataset_size, dataset)
