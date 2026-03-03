
import torch
import torch.nn as nn
import torch.nn.functional as F

class RBRModule(nn.Module):
    """
    RBR Module that queries the vector DB and computes a consensus feature.
    """
    def __init__(self, rag_store=None):
        super(RBRModule, self).__init__()
        self.rag_store = rag_store

    def forward(self, query_embeddings):
        """
        query_embeddings: [Batch, 256]
        Returns: [Batch, 1] consensus feature
        """
        batch_size = query_embeddings.shape[0]
        device = query_embeddings.device
        
        # If no store or store empty, return 0
        if self.rag_store is None or self.rag_store.collection.count() == 0:
            return torch.zeros(batch_size, 1, device=device)

        # Query top 3
        # retrieve returns (embeddings, signals, distances)
        # We need distances: [Batch, 3]
        _, _, distances = self.rag_store.retrieve(query_embeddings, n_results=3)
        
        if distances is None:
             return torch.zeros(batch_size, 1, device=device)
             
        distances = distances.to(device)
        
        # Determine consensus weight
        # User logic: similarity_score = 1.0 - (sum(distances) / len(distances))
        # distances is [Batch, 3]
        avg_distance = torch.mean(distances, dim=1, keepdim=True)
        similarity_score = 1.0 - avg_distance
        
        # Clamp to reasonable range [0, 1] usually, but distances can be > 1 in Euclidean?
        # ChromaDB cosine distance is 1 - CosSim. Range [0, 2].
        # If distance is 0 -> Sim 1. Score 1.
        # If distance is 0.5 -> Sim 0.5. Score 0.5.
        # If distance > 1 (negative correlation) -> Score < 0.
        # RBR context is standard float.
        
        return similarity_score

class HybridCAVN(nn.Module):
    def __init__(self, cnn_backbone, num_context_features=4):
        """
        Base HybridCAVN
        """
        super(HybridCAVN, self).__init__()
        self.cnn = cnn_backbone
        
        self.context_net = nn.Sequential(
            nn.Linear(num_context_features, 8),
            nn.ReLU(),
            nn.BatchNorm1d(8),
            nn.Linear(8, 4),
            nn.ReLU()
        )
        
        self.fusion = nn.Sequential(
            nn.Linear(1 + 4, 8),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(8, 1) # Final Logit
        )

    def forward(self, x, context):
        cnn_out_logit, cnn_embedding = self.cnn(x) 
        context_out = self.context_net(context) * 2.0
        combined = torch.cat((cnn_out_logit, context_out), dim=1)
        prediction = self.fusion(combined)
        return prediction, cnn_embedding

class HybridCAVNWithRBR(nn.Module):
    """
    HybridCAVN + RBR as requested.
    Late Fusion: CNN (256) + Context (4) + RBR Context (1) -> 64 -> 1
    Note: Base CNNClassifier returns [Batch, 256] embedding.
    """
    def __init__(self, cnn_backbone, num_context_features=4, rag_store=None):
        super(HybridCAVNWithRBR, self).__init__()
        self.cnn = cnn_backbone # Outputs 256 via .cnn(x) -> logit, embedding
        
        # Context Branch (Same as base)
        self.context_net = nn.Sequential(
            nn.Linear(num_context_features, 16),
            nn.ReLU(),
            nn.Linear(16, 32),
            nn.ReLU()
        )
        
        self.rbr_module = RBRModule(rag_store)
        
        # Late Fusion
        # Input: 256 (CNN) + 32 (Context) + 1 (RBR) = 289
        self.fusion_layer = nn.Sequential(
             nn.Linear(256 + 32 + 1, 64),
             nn.ReLU(),
             nn.Linear(64, 1)
        )

    def forward(self, x, context):
        # 1. Feature Extraction
        # CNNClassifier returns (logit, embedding). We want embedding.
        _, cnn_feats = self.cnn(x) # [Batch, 256]
        
        # Context
        stat_feats = self.context_net(context) # [Batch, 32]
        
        # 2. RBR
        rbr_context = self.rbr_module(cnn_feats) # [Batch, 1]
        
        # 3. Late Fusion
        combined = torch.cat((cnn_feats, stat_feats, rbr_context), dim=1)
        
        # 4. Final Classification
        prediction = self.fusion_layer(combined)
        
        return prediction, cnn_feats