import torch
import torch.nn as nn
import torch.nn.functional as F

class HybridCAVN(nn.Module):
    def __init__(self, cnn_backbone, num_context_features=4):

        super(HybridCAVN, self).__init__()
        self.cnn = cnn_backbone
        
        # Context Branch: Process statistical features
        self.context_net = nn.Sequential(
            nn.Linear(num_context_features, 8),
            nn.ReLU(),
            nn.BatchNorm1d(8),
            nn.Linear(8, 4),
            nn.ReLU()
        )
        
        # Fusion Layer: CNN output (1 dim) + Context output (4 dims)
        self.fusion = nn.Sequential(
            nn.Linear(1 + 4, 8),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(8, 1)
        )

    def forward(self, x, context):
        cnn_out = self.cnn(x)
        
        context_out = self.context_net(context)
        
        context_out = context_out * 2.0
        
        # 4. Concatenate
        combined = torch.cat((cnn_out, context_out), dim=1)
        
        return self.fusion(combined)