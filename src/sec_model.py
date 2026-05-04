import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Tuple, Optional
import math


class SemanticResonanceLayer(nn.Module):
    """Core component that implements cognitive resonance based on semantic similarity"""
    
    def __init__(self, hidden_dim: int, num_heads: int = 8):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        
        # Multi-head attention for semantic alignment
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        
        # Resonance amplifier - learns to boost semantically relevant features
        self.resonance_gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid()
        )
        
        # Semantic stability tracker
        self.stability_tracker = nn.Parameter(torch.ones(num_heads))
        
    def forward(self, x: torch.Tensor, target_context: torch.Tensor) -> torch.Tensor:
        """
        Apply semantic resonance to amplify relevant features
        
        Args:
            x: Input tensor [batch_size, seq_len, hidden_dim]
            target_context: Target semantic context [batch_size, hidden_dim]
            
        Returns:
            Resonance-amplified output
        """
        batch_size, seq_len = x.shape[:2]
        
        # Generate attention components
        Q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim)
        K = self.k_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim)
        V = self.v_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim)
        
        # Compute attention with target context guidance
        target_expanded = target_context.unsqueeze(1).unsqueeze(2).expand(-1, seq_len, self.num_heads, -1)
        context_similarity = torch.cosine_similarity(V, target_expanded, dim=-1)
        
        # Resonance calculation
        resonance_strength = torch.softmax(context_similarity * self.stability_tracker, dim=1)
        
        # Apply resonance weights to values
        resonant_values = V * resonance_strength.unsqueeze(-1)
        
        # Combine heads
        output = resonant_values.view(batch_size, seq_len, self.hidden_dim)
        
        # Apply resonance gate based on context matching
        combined_features = torch.cat([output, target_context.unsqueeze(1).expand(-1, seq_len, -1)], dim=-1)
        resonance_gate = self.resonance_gate(combined_features)
        
        return output * resonance_gate


class EchoMemoryBank(nn.Module):
    """Dynamic memory bank that stores and retrieves semantic patterns"""
    
    def __init__(self, vocab_size: int, embedding_dim: int, max_memories: int = 1000):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.max_memories = max_memories
        
        # Memory storage
        self.memory_keys = nn.Parameter(torch.randn(max_memories, embedding_dim))
        self.memory_values = nn.Parameter(torch.randn(max_memories, embedding_dim))
        self.memory_strengths = nn.Parameter(torch.zeros(max_memories))  # How strongly each memory resonates
        
        # Memory update network
        self.update_gate = nn.Linear(embedding_dim * 2, 1)
        self.write_weight = nn.Linear(embedding_dim * 2, 1)
        
    def forward(self, query: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Retrieve most resonant memories for the query"""
        # Compute similarity with stored memories
        similarities = F.cosine_similarity(query.unsqueeze(1), self.memory_keys.unsqueeze(0), dim=-1)
        
        # Apply resonance weighting
        weighted_similarities = similarities * torch.sigmoid(self.memory_strengths.unsqueeze(0))
        
        # Get top-k resonant memories
        top_k = min(5, self.max_memories)
        top_similarities, top_indices = torch.topk(weighted_similarities, k=top_k, dim=-1)
        
        # Retrieve corresponding values
        selected_values = self.memory_values[top_indices]  # [batch_size, top_k, embedding_dim]
        
        # Weight by similarity
        attention_weights = F.softmax(top_similarities.unsqueeze(-1), dim=1)
        attended_memory = torch.sum(attention_weights * selected_values, dim=1)
        
        return attended_memory, top_similarities
    
    def update_memory(self, new_embeddings: torch.Tensor, importance_scores: torch.Tensor):
        """Update memory bank with new embeddings"""
        batch_size = new_embeddings.size(0)
        
        # Find weakest memories to replace
        _, weak_indices = torch.topk(-self.memory_strengths, k=batch_size)
        
        # Update memory keys and values
        self.memory_keys.data[weak_indices] = new_embeddings.detach()
        self.memory_values.data[weak_indices] = new_embeddings.detach()
        self.memory_strengths.data[weak_indices] = importance_scores.detach()


class SemanticEchoChamber(nn.Module):
    """Main SEC model combining resonance layers and echo memory"""
    
    def __init__(self, 
                 vocab_size: int, 
                 embedding_dim: int = 512, 
                 hidden_dim: int = 512, 
                 num_layers: int = 4,
                 max_memories: int = 1000):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.position_encoding = nn.Parameter(torch.randn(512, embedding_dim))
        
        # Resonance layers
        self.resonance_layers = nn.ModuleList([
            SemanticResonanceLayer(hidden_dim) for _ in range(num_layers)
        ])
        
        # Echo memory bank
        self.echo_memory = EchoMemoryBank(vocab_size, embedding_dim, max_memories)
        
        # Output projection
        self.output_projection = nn.Linear(hidden_dim, vocab_size)
        
        # Semantic steering vector (learnable context)
        self.semantic_steer = nn.Parameter(torch.randn(embedding_dim))
        
    def forward(self, 
                input_ids: torch.Tensor, 
                target_context: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Forward pass with semantic resonance
        
        Args:
            input_ids: Input token IDs [batch_size, seq_len]
            target_context: Optional target semantic context
            
        Returns:
            Dictionary with outputs and intermediate states
        """
        batch_size, seq_len = input_ids.shape
        
        # Embed inputs
        x = self.embedding(input_ids)
        
        # Add position encoding
        pos_enc = self.position_encoding[:seq_len].unsqueeze(0).expand(batch_size, -1, -1)
        x = x + pos_enc
        
        # Use provided context or default semantic steer
        if target_context is None:
            target_context = self.semantic_steer.expand(batch_size, -1)
        
        # Pass through resonance layers
        for layer in self.resonance_layers:
            x = layer(x, target_context)
        
        # Integrate with echo memory
        memory_output, memory_attention = self.echo_memory(target_context)
        memory_output = memory_output.unsqueeze(1).expand(-1, seq_len, -1)
        
        # Combine resonance output with memory
        combined_output = x + 0.3 * memory_output
        
        # Project to vocabulary
        logits = self.output_projection(combined_output)
        
        return {
            'logits': logits,
            'memory_attention': memory_attention,
            'semantic_context': target_context
        }
    
    def generate(self, 
                 prompt_ids: torch.Tensor, 
                 max_length: int = 50,
                 temperature: float = 0.8,
                 target_context: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Autoregressive generation with semantic steering"""
        generated = prompt_ids.clone()
        
        for _ in range(max_length):
            # Forward pass
            outputs = self.forward(generated, target_context)
            next_logits = outputs['logits'][:, -1, :] / temperature
            
            # Sample next token
            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, 1)
            
            # Append to generated sequence
            generated = torch.cat([generated, next_token], dim=1)
            
            # Stop if end token (assuming 0 is end token)
            if next_token.item() == 0:
                break
                
        return generated
