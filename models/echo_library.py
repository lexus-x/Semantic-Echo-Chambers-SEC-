"""Library of semantic echo patterns for different contexts"""

import torch
import numpy as np
from typing import Dict, List, Tuple


class EchoLibrary:
    """Predefined semantic echo patterns for different domains"""
    
    def __init__(self):
        self.patterns = {}
        self._initialize_patterns()
    
    def _initialize_patterns(self):
        """Initialize various semantic echo patterns"""
        # Creative writing pattern
        self.patterns['creative_writing'] = {
            'context_vector': torch.randn(512) * 0.5,
            'resonance_boost': 0.8,
            'memory_bias': ['story', 'character', 'plot', 'scene', 'narrative'],
            'description': 'Enhances creative narrative elements'
        }
        
        # Technical explanation pattern
        self.patterns['technical_explanation'] = {
            'context_vector': torch.randn(512) * 0.5,
            'resonance_boost': 0.9,
            'memory_bias': ['explanation', 'concept', 'process', 'function', 'mechanism'],
            'description': 'Focuses on technical clarity and logical flow'
        }
        
        # Conversational pattern
        self.patterns['conversation'] = {
            'context_vector': torch.randn(512) * 0.5,
            'resonance_boost': 0.6,
            'memory_bias': ['response', 'question', 'topic', 'engagement', 'flow'],
            'description': 'Maintains conversational coherence and engagement'
        }
        
        # Emotional support pattern
        self.patterns['emotional_support'] = {
            'context_vector': torch.randn(512) * 0.5,
            'resonance_boost': 0.7,
            'memory_bias': ['understanding', 'empathy', 'support', 'validation', 'comfort'],
            'description': 'Amplifies empathetic and supportive elements'
        }
    
    def get_pattern(self, name: str) -> Dict:
        """Get a specific echo pattern by name"""
        if name not in self.patterns:
            raise ValueError(f"Unknown pattern: {name}")
        return self.patterns[name]
    
    def list_patterns(self) -> List[str]:
        """List all available patterns"""
        return list(self.patterns.keys())
    
    def get_random_pattern(self) -> Tuple[str, Dict]:
        """Get a random pattern"""
        import random
        name = random.choice(list(self.patterns.keys()))
        return name, self.patterns[name]


def create_sample_echo_library():
    """Create and return a sample echo library"""
    return EchoLibrary()
