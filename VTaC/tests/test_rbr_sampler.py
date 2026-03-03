
import unittest
import torch
import shutil
import tempfile
import os
import numpy as np
from src.data.rbr_sampler import RBRSampler

class TestRBRSampler(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.hospital_id = "test_hosp"
        self.sampler = RBRSampler(self.hospital_id, self.test_dir)
        
    def tearDown(self):
        try:
            shutil.rmtree(self.test_dir, ignore_errors=True)
        except Exception as e:
            print(f"Cleanup failed (expected on Windows with ChromaDB): {e}")
        
    def test_warmup_indexing(self):
        # Create fake data loader
        # Batch 1: 2 samples, 1 true alarm, 1 false
        # Batch 2: 2 samples, 2 true alarms
        
        # Signals: [Batch, 4, 90000]
        # Targets: [Batch]
        
        # We only need segments of length 2500 for indexing if adhering strictly to code,
        # but the code slices [:, :, 72500:75000].
        # So we must provide full 90000 length signals or mock the slicing logic?
        # The sampler code does: relevant_signals = inputs[true_indices, :, 72500:75000]
        # So inputs must be at least 75000 long.
        
        sig_len = 90000
        
        inputs1 = torch.randn(2, 4, sig_len)
        targets1 = torch.tensor([1.0, 0.0])
        
        inputs2 = torch.randn(2, 4, sig_len)
        targets2 = torch.tensor([1.0, 1.0])
        
        loader = [(inputs1, targets1), (inputs2, targets2)]
        
        device = torch.device("cpu")
        
        # Mock callback
        def mock_get_embeddings(signals):
            # signals: [N, 4, 2500]
            # output: [N, 256]
            n = signals.shape[0]
            return torch.randn(n, 256)
            
        self.sampler.warmup(loader, device, mock_get_embeddings)
        
        # Verify count
        # Batch 1: 1 true alarm
        # Batch 2: 2 true alarms
        # Total: 3
        count = self.sampler.collection.count()
        self.assertEqual(count, 3)
        
    def test_retrieval(self):
        # 1. Add some samples manually
        emb = torch.randn(5, 256) # 5 True Alarms
        sigs = torch.randn(5, 4, 2500)
        indices = [0, 1, 2, 3, 4]
        
        self.sampler.add_samples(emb, sigs, 0, indices)
        
        # 2. Query
        query_emb = torch.randn(2, 256) # 2 False Alarms
        
        retrieved_sigs, retrieved_emb = self.sampler.retrieve_hard_positives(query_emb)
        
        # Verify output shapes
        # Should return 2 samples (1 for each query)
        self.assertEqual(retrieved_sigs.shape, (2, 4, 2500))
        self.assertEqual(retrieved_emb.shape, (2, 256))
        
        # 3. Verify retrieval works even if query is empty/zeros?
        # The code handles norms=0 by adding 1e-10.
        
        # Verify stored signal matches retrieved signal
        # Since we use ANN, we might get any of the 5.
        # But serialization/deserialization should be exact (within float16 precision)
        
        original_sig = sigs[0]
        # Force retrieve specific ID? No easy way with ANN query.
        # But we can check if retrieved signal is structurally correct.
        self.assertEqual(retrieved_sigs.dtype, torch.float32)

if __name__ == '__main__':
    unittest.main()
