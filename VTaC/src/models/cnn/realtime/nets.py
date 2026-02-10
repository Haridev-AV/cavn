import torch
import torch.nn as nn


class CNNClassifier(nn.Module):
    def __init__(
        self,
        inputs,
        window_sizes=[25, 50, 100, 150],
        feature_size=64,
        window=90000,
        hidden_signal=128,
        hidden_alarm=64,
        dropout=0.0,
    ):
        super(CNNClassifier, self).__init__()

        self.window = window
        self.hidden_signal = hidden_signal
        self.hidden_alarm = hidden_alarm
        # Use reasonable dropout for conv layers (max 0.2, default 0.05 for stability)
        # Lower dropout in conv layers to prevent gradient instability
        conv_dropout = min(dropout * 0.5, 0.15) if dropout > 0 else 0.05
        self.convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Dropout(p=conv_dropout),
                    nn.Conv1d(inputs, feature_size, kernel_size=h, stride=5, padding=1),
                    nn.BatchNorm1d(feature_size),
                    nn.ReLU(),
                    nn.Conv1d(
                        feature_size, feature_size, kernel_size=h, stride=5, padding=1
                    ),
                    nn.BatchNorm1d(feature_size),
                    nn.AdaptiveMaxPool1d(1),
                )
                for h in window_sizes
            ]
        )

        self.signal_feature = nn.Sequential(
            nn.Linear(feature_size * len(window_sizes), self.hidden_signal),
            nn.BatchNorm1d(self.hidden_signal),
            nn.ReLU(),
        )

        self.rule_based_label = nn.Sequential(
            nn.Linear(1, self.hidden_alarm),
            nn.BatchNorm1d(self.hidden_alarm),
            nn.ReLU(),
        )

        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(self.hidden_signal, 1),
        )
        
        # Initialize weights properly to prevent NaN
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize weights with Xavier/Kaiming initialization"""
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, signal, random_s=None):
        # Apply parallel convolutions with different kernel sizes
        conv_outputs = []
        for conv in self.convs:
            conv_out = conv(signal)  # Each conv block outputs [batch, feature_size, 1]
            conv_outputs.append(conv_out)

        # Concatenate along feature dimension: [batch, feature_size * num_convs, 1]
        signal = torch.cat(conv_outputs, dim=1)

        # Flatten to [batch, feature_size * num_convs] for fully connected layers
        signal = signal.view(signal.size(0), -1)
        s_f = self.signal_feature(signal)

        if random_s is not None:
            # Apply same parallel convolutions to random segment
            random_conv_outputs = []
            for conv in self.convs:
                random_conv_out = conv(random_s)
                random_conv_outputs.append(random_conv_out)

            random_s = torch.cat(random_conv_outputs, dim=1)
            random_s = random_s.view(random_s.size(0), -1)
            random_s = self.signal_feature(random_s)

            return self.classifier(s_f), s_f, random_s

        # RBR Modification: Return embedding if requested
        # The embedding is s_f which has shape [batch, hidden_signal]
        # hidden_signal is 128 by default, but we need 258 for RBR as per prompt?
        # Wait, the prompt said "258-dim embedding". 
        # Let's check where 258 comes from. 
        # 4 convs * 64 features = 256. 
        # Plus maybe some other features? 
        # The user prompt said: "258-dim embedding ... from the multi-scale CNN branch".
        # If window_sizes has 4 elements and feature_size is 64, then 4*64 = 256.
        # If we concatenate something else?
        # For now, I will return s_f. 
        # Note: s_f is the output of self.signal_feature(signal).
        # self.signal_feature reduces it to self.hidden_signal (128).
        # The raw concatenated conv output is 256 dims (4*64).
        # The prompt says "output from the multi-scale CNN branch". 
        # That sounds like the raw concatenated output 'signal' BEFORE 'signal_feature' projection.
        # 'signal' has shape [batch, 256].
        # 258? Maybe 256 + 2 features? 
        # The HybridCAVN adds 4 features.
        # Let's return the raw 'signal' (256 dims) + maybe append 2 placeholders or just return 'signal' 
        # and let the scaler handle it?
        # Actually, let's look at the code again.
        # signal = torch.cat(conv_outputs, dim=1) -> [batch, 256, 1]
        # signal = signal.view(...) -> [batch, 256]
        # This matches the "multi-scale CNN branch" description best.
        # I will return this 256-dim vector. The "258" might be a typo or include 2 extra metadata fields 
        # (like hr, zcr) in the user's mind, but the CNN itself outputs 256.
        # I'll stick to returning the raw CNN features.
        
        return self.classifier(s_f), signal
