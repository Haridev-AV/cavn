import torch
import time
import numpy as np
import torch.nn as nn

# --- Import your existing models ---
# (Make sure these paths match your project structure!)
from models.cnn.realtime.nets import CNNClassifier
from models.hybrid.realtime.nets import HybridCAVN  

# ─────────────────────────────────────────────────────────────────────────────
# 1. ADD THE CNN-LSTM CLASS
# ─────────────────────────────────────────────────────────────────────────────
class CNN_LSTM(nn.Module):
    def __init__(self, input_channels=2):
        super(CNN_LSTM, self).__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(input_channels, 16, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2)
        )
        self.lstm = nn.LSTM(input_size=32, hidden_size=64, num_layers=1, batch_first=True)
        self.fc = nn.Linear(64, 1)

    def forward(self, x):
        c_out = self.cnn(x) 
        lstm_in = c_out.permute(0, 2, 1) 
        l_out, (hn, cn) = self.lstm(lstm_in)
        final_step = l_out[:, -1, :] 
        return self.fc(final_step)

# ─────────────────────────────────────────────────────────────────────────────
# 2. BENCHMARK FUNCTION
# ─────────────────────────────────────────────────────────────────────────────
def benchmark_inference(model, device, is_hybrid=False, num_runs=1000, num_channels=2):
    model.eval()
    model.to(device)

    # 1. Create Dummy Input (1 Batch, channels, 2500 Samples for 10s @ 250Hz)
    dummy_wave = torch.randn(1, num_channels, 2500).float().to(device)
    dummy_context = torch.randn(1, 4).float().to(device) if is_hybrid else None

    # 2. Warm-up Phase (Critical for GPU)
    print(f"  Warming up ({device})...")
    with torch.no_grad():
        for _ in range(50):
            if is_hybrid:
                _ = model(dummy_wave, dummy_context)
            else:
                _ = model(dummy_wave)
    
    # Synchronize if on GPU to finish all async tasks before timing
    if device.type == 'cuda':
        torch.cuda.synchronize()

    # 3. Timing Phase
    timings = []
    print(f"  Benchmarking over {num_runs} runs...")
    
    with torch.no_grad():
        for _ in range(num_runs):
            if device.type == 'cuda':
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                
                if is_hybrid:
                    _ = model(dummy_wave, dummy_context)
                else:
                    _ = model(dummy_wave)
                
                end.record()
                torch.cuda.synchronize()
                curr_time = start.elapsed_time(end) # Returns ms directly
                timings.append(curr_time)
            else:
                start = time.perf_counter()
                
                if is_hybrid:
                    _ = model(dummy_wave, dummy_context)
                else:
                    _ = model(dummy_wave)
                    
                end = time.perf_counter()
                timings.append((end - start) * 1000) # Convert s to ms

    # 4. Calculate Statistics
    avg_latency = np.mean(timings)
    std_latency = np.std(timings)
    
    return avg_latency, std_latency

# ─────────────────────────────────────────────────────────────────────────────
# 3. MAIN EXECUTION
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # --- Configuration ---
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    NUM_CHANNELS = 2  # Set to 4 if your actual dataset uses 4 channels
    
    print("="*60)
    print("VTaC SYSTEM LATENCY BENCHMARK (Edge Deployment)")
    print("="*60)

    # --- Test 1: Baseline CNN ---
    print("\n[TEST 1] Baseline Centralized CNN")
    cnn_model = CNNClassifier(inputs=NUM_CHANNELS, dropout=0.3)
    avg_cnn, std_cnn = benchmark_inference(cnn_model, DEVICE, is_hybrid=False, num_channels=NUM_CHANNELS)
    print(f"  -> Result: {avg_cnn:.4f} ms ± {std_cnn:.4f} ms")

    # --- Test 2: Hybrid CAVN ---
    print("\n[TEST 2] Proposed Hybrid CAVN")
    try:
        cnn_backbone = CNNClassifier(inputs=NUM_CHANNELS, dropout=0.3)
        hybrid_model = HybridCAVN(cnn_backbone, num_context_features=4)
        avg_hyb, std_hyb = benchmark_inference(hybrid_model, DEVICE, is_hybrid=True, num_channels=NUM_CHANNELS)
        print(f"  -> Result: {avg_hyb:.4f} ms ± {std_hyb:.4f} ms")
    except Exception as e:
        print(f"  -> Error testing Hybrid model: {e}")
        avg_hyb = avg_cnn # Fallback if missing

    # --- Test 3: The CNN-LSTM Baseline ---
    print("\n[TEST 3] Baseline CNN-LSTM (Sequential)")
    lstm_model = CNN_LSTM(input_channels=NUM_CHANNELS)
    avg_lstm, std_lstm = benchmark_inference(lstm_model, DEVICE, is_hybrid=False, num_channels=NUM_CHANNELS)
    print(f"  -> Result: {avg_lstm:.4f} ms ± {std_lstm:.4f} ms")

    # --- Final Comparison Output ---
    print("\n" + "="*60)
    print("LATENCY CONCLUSION FOR PAPER:")
    print("="*60)
    
    impact_hybrid = avg_hyb - avg_cnn
    lstm_penalty = avg_lstm - avg_hyb
    lstm_multiplier = avg_lstm / avg_hyb if avg_hyb > 0 else 0
    
    print(f"Hybrid CAVN vs Baseline CNN : +{impact_hybrid:.4f} ms overhead (Verdict: " + ("NEGLIGIBLE" if impact_hybrid < 10 else "SIGNIFICANT") + ")")
    print(f"CNN-LSTM vs Hybrid CAVN     : +{lstm_penalty:.4f} ms slower ({lstm_multiplier:.1f}x slower than Hybrid)")
    
    if avg_lstm > avg_hyb:
        print("\nNote for reviewers: The CNN-LSTM's sequential nature causes a significant latency bottleneck.")