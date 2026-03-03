
import unittest
import torch
import shutil
import tempfile
import os
import sys

# Add project root to sys.path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

from src.data.rag_store import GlobalRAGStore

class TestGlobalRAGStore(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.store = GlobalRAGStore(self.test_dir, collection_name="test_collection")
        
    def tearDown(self):
        try:
            shutil.rmtree(self.test_dir, ignore_errors=True)
        except Exception as e:
            print(f"Cleanup failed: {e}")
            
    def test_add_and_retrieve(self):
        # 1. Add some dummy embeddings
        emb = torch.randn(5, 256)
        sigs = torch.randn(5, 4, 2500)
        indices = [0, 1, 2, 3, 4]
        
        self.store.add_batch(emb, sigs, 0, indices)
        
        # Verify count
        self.assertEqual(self.store.collection.count(), 5)
        
        # 2. Retrieve
        query = torch.randn(1, 256)
        r_emb, r_sig = self.store.retrieve(query, n_results=1)
        
        self.assertIsNotNone(r_emb)
        self.assertIsNotNone(r_sig)
        self.assertEqual(r_emb.shape, (1, 256))
        self.assertEqual(r_sig.shape, (1, 4, 2500))
        
    def test_persistence(self):
        # 1. Add data
        emb = torch.randn(2, 256)
        sigs = torch.randn(2, 4, 2500)
        indices = [10, 11]
        self.store.add_batch(emb, sigs, 1, indices)
        
        # 2. Re-initialize store with same path
        store2 = GlobalRAGStore(self.test_dir, collection_name="test_collection")
        self.assertEqual(store2.collection.count(), 2)

if __name__ == '__main__':
    unittest.main()
