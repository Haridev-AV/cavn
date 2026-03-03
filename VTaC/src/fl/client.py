import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import os
import flwr as fl
from sklearn.metrics import roc_auc_score
from scipy.stats import kurtosis, skew

# Import Models
from src.models.cnn.realtime.nets import CNNClassifier
from src.models.hybrid.realtime.nets import HybridCAVN
from src.models.losses import FocalLoss

# Conditionally import tools based on model type
def get_model_tools(model_type):
    if model_type.lower() == "hybrid":
        from src.models.hybrid.realtime.tools import Dataset_train, train_model, eval_model
    else:  # default to cnn
        from src.models.cnn.realtime.tools import Dataset_train, train_model, eval_model
    return Dataset_train, train_model, eval_model

# Import tools will be done dynamically in __init__ 

class VTaCClient(fl.client.NumPyClient):
    def __init__(self, hospital_id, data_dir, params, model_type="cnn", use_focal_loss=False, use_rbr=False, fn_penalty=5.0, fp_penalty=1.0):
        self.hospital_id = hospital_id
        self.data_dir = data_dir
        self.params = params
        self.model_type = model_type.lower()
        self.use_focal_loss = use_focal_loss
        self.use_rbr = use_rbr
        self.fn_penalty = fn_penalty
        self.fp_penalty = fp_penalty
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Dynamically import tools based on model type
        self.Dataset_train, self.train_model, self.eval_model = get_model_tools(self.model_type)

        # Reproducibility
        torch.manual_seed(params["seed"])
        np.random.seed(params["seed"])

        self.load_data()
        self.initialize_model()
        
        # Initialize RBR Sampler if enabled
        if self.use_rbr:
            from src.data.rbr_sampler import RBRSampler
            self.rbr_sampler = RBRSampler(self.hospital_id, self.data_dir)
            
            # Run Warmup Phase
            def get_embeddings(signal_segment):
                signal_segment = signal_segment.to(self.device)
                with torch.no_grad():
                    if self.model_type == "hybrid":
                         context = self.get_context_features(signal_segment)
                         _, embeddings = self.model(signal_segment, context)
                    else:
                         _, embeddings = self.model(signal_segment)
                return embeddings

            self.rbr_sampler.warmup(self.train_loader, self.device, get_embeddings)
        else:
            self.rbr_sampler = None

    def initialize_model(self):
        """Clean initialization logic"""
        # 1. Base CNN
        base_cnn = CNNClassifier(
            inputs=self.num_channels,
            dropout=self.params["dropout"],
            # Ensure features match what RBR expects? 
            # RBR expects embeddings. CNN output is fine.
        ).to(self.device)

        if self.model_type == "hybrid":
            print(f"Hospital {self.hospital_id}: Initializing HybridCAVN")
            # Wrap the CNN in the Hybrid architecture
            self.model = HybridCAVN(base_cnn, num_context_features=4).to(self.device)
        else:
            print(f"Hospital {self.hospital_id}: Initializing Baseline CNN")
            self.model = base_cnn

        # Optimizer
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.params["learning_rate"],
            weight_decay=self.params["adam_weight_decay"]
        )
        
        # Loss Function
        if self.use_focal_loss:
            print(f"Hospital {self.hospital_id}: Using Focal Loss")
            self.criterion = FocalLoss(
                alpha=self.params.get("focal_alpha", 0.75),
                gamma=self.params.get("focal_gamma", 2.0)
            )
        else:
            print(f"Hospital {self.hospital_id}: Using BCEWithLogitsLoss")
            self.criterion = nn.BCEWithLogitsLoss(
                pos_weight=torch.tensor([self.params["weighted_class"]]).to(self.device)
            )

    def load_data(self):
        # ... (Keep your existing data loading logic exactly as is) ...
        # Ensure drop_last=True for train_loader
        train_x, train_y, _ = torch.load(os.path.join(self.data_dir, "train.pt"))
        val_x, val_y, _ = torch.load(os.path.join(self.data_dir, "val.pt"))
        
        # Basic Preprocessing
        zero_nans = lambda x: torch.nan_to_num(x, 0)
        train_x = torch.clamp(zero_nans(train_x), -10, 10)
        val_x = torch.clamp(zero_nans(val_x), -10, 10)

        self.num_channels = train_x.shape[1]
        self.train_loader = DataLoader(
            self.Dataset_train(train_x, train_y), 
            batch_size=self.params["batch_size"], shuffle=True, drop_last=True
        )
        self.val_loader = DataLoader(
            self.Dataset_train(val_x, val_y), 
            batch_size=self.params["batch_size"], shuffle=False
        )

    def get_context_features(self, x_batch):
        """Extract statistical features on CPU"""
        x_np = x_batch.cpu().numpy()
        features = []
        for i in range(x_np.shape[0]):
            ecg = x_np[i, 0, :]
            # Safety check for constant signals (prevents NaN in kurtosis/skew)
            if np.std(ecg) < 1e-6:
                features.append([0, 0, 0, 0])
                continue
                
            k = kurtosis(ecg, fisher=True, bias=False)
            s = skew(ecg, bias=False)
            # Simple zero crossing rate
            zcr = ((ecg[:-1] * ecg[1:]) < 0).sum()
            # Placeholder for HR diff or other features
            hr = 0.0 
            features.append([k, s, zcr, hr])
            
        return torch.tensor(features, dtype=torch.float32).to(self.device)

    def forward_pass(self, batch):
        """Handles data routing for both CNN and Hybrid modes"""
        inputs, targets = batch
        inputs, targets = inputs.to(self.device), targets.to(self.device)

        if self.model_type == "hybrid":
            context = self.get_context_features(inputs)
            # Unpack tuple output
            outputs, _ = self.model(inputs, context)
        else:
            # Unpack tuple output
            outputs, _ = self.model(inputs)
            
        return outputs, targets

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        self.model.train()
        
        epoch_loss = 0.0
        batches = 0
        
        for epoch in range(self.params["local_epochs"]):
            for batch in self.train_loader:
                self.optimizer.zero_grad()
                
                # Use the proper training pipeline from tools.py
                # PASS RBR SAMPLER
                loss, _, _, _ = self.train_model(
                    batch, 
                    self.model, 
                    self.criterion, 
                    self.device, 
                    weight=self.params.get("differ_loss_weight", 0.0),
                    rbr_sampler=self.rbr_sampler
                )
                
                # Ensure gradient calculation with tiny epsilon
                loss = loss + 1e-6
                
                # Backward pass
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
                
                epoch_loss += loss.item()
                batches += 1

        avg_loss = epoch_loss / batches if batches > 0 else 0.0
        
        # Calculate training metrics
        train_metrics = self.evaluate_metrics(self.train_loader, subset=True)
        print(f"Hospital {self.hospital_id} Train: Loss {avg_loss:.4f}, AUC {train_metrics['AUC']:.4f}")
        
        return self.get_parameters({}), len(self.train_loader.dataset), {
            "loss": avg_loss, 
            "AUC": train_metrics["AUC"]
        }

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        self.model.eval()
        
        val_metrics = self.evaluate_metrics(self.val_loader)
        print(f"Hospital {self.hospital_id} Eval: AUC {val_metrics['AUC']:.4f}, Score {val_metrics['Score']:.2f}")
        
        return val_metrics["loss"], len(self.val_loader.dataset), val_metrics

    def evaluate_metrics(self, loader, subset=False):
        """Unified metric calculation for train/val with threshold optimization"""
        total_loss = 0.0
        all_preds = []
        all_targets = []
        batches = 0
        
        # If subset is True, only check first 50 batches to save time
        limit = 50 if subset else float('inf')

        with torch.no_grad():
            for i, batch in enumerate(loader):
                if i >= limit: break
                
                # Use the proper evaluation pipeline from tools.py
                loss, predictions, targets = self.eval_model(
                    batch, 
                    self.model, 
                    self.criterion, 
                    self.device
                )
                
                total_loss += loss.item()
                # predictions are already sigmoid-applied in eval_model
                all_preds.extend(torch.sigmoid(predictions).cpu().numpy())
                all_targets.extend(targets.cpu().numpy())
                batches += 1
        
        # Convert to numpy arrays
        all_preds = np.array(all_preds)
        all_targets = np.array(all_targets)
        
        # Calculate AUC
        try:
            auc = roc_auc_score(all_targets, all_preds)
        except:
            auc = 0.5
        
        # Granular Threshold Search: scan from 0.01 to 0.99 with 100 steps
        best_score = -np.inf
        best_metrics = None
        best_thresh = 0.5
        
        thresholds = np.linspace(0.01, 0.99, 99)
        
        for thresh in thresholds:
            preds_bin = (all_preds >= thresh).astype(int)
            
            TP = ((preds_bin == 1) & (all_targets == 1)).sum()
            TN = ((preds_bin == 0) & (all_targets == 0)).sum()
            FP = ((preds_bin == 1) & (all_targets == 0)).sum()
            FN = ((preds_bin == 0) & (all_targets == 1)).sum()
            
            TPR = TP / (TP + FN) if (TP + FN) > 0 else 0
            TNR = TN / (TN + FP) if (TN + FP) > 0 else 0
            # Objective-Fitting Score: Minimize cost of missed alarms (FN)
            total_cost = (self.fn_penalty * FN) + (self.fp_penalty * FP)
            max_cost = (self.fn_penalty * (all_targets == 1).sum()) + (self.fp_penalty * (all_targets == 0).sum())
            Score = 100 * (1 - total_cost / max_cost) if max_cost > 0 else 50.0
            
            if Score > best_score:
                best_score = Score
                best_thresh = thresh
                best_metrics = {
                    "TPR": TPR * 100,
                    "TNR": TNR * 100,
                    "Score": Score
                }
        
        return {
            "loss": total_loss / batches if batches > 0 else 0,
            "AUC": auc,
            "TPR": best_metrics["TPR"],
            "TNR": best_metrics["TNR"],
            "Score": best_metrics["Score"],
            "Threshold": float(best_thresh)
        }

    # Helper methods for Flower
    def get_parameters(self, config):
        return [val.cpu().detach().numpy() for val in self.model.parameters()]

    def set_parameters(self, parameters):
        params_dict = zip(self.model.parameters(), parameters)
        with torch.no_grad():
            for param, param_np in params_dict:
                param.copy_(torch.from_numpy(param_np))

def create_client(hospital_id, data_dir, model_type="cnn", use_focal_loss=False, use_rbr=False, fn_penalty=5.0, fp_penalty=1.0):
    params = {
        "batch_size": 32,
        "learning_rate": 0.001, 
        "adam_weight_decay": 0.0001,
        "weighted_class": 10.0, # Changed from 2.0 to 10.0 for higher sensitivity
        "focal_alpha": 0.75,
        "focal_gamma": 2.0,
        "dropout": 0.3,
        "local_epochs": 1,
        "seed": 42 + hospital_id
    }
    return VTaCClient(hospital_id, data_dir, params, model_type, use_focal_loss, use_rbr, fn_penalty, fp_penalty)