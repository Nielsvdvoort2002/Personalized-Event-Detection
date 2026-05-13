import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import weight_norm
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import optuna
from tqdm.auto import tqdm
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve, auc, precision_recall_curve
from sklearn.model_selection import StratifiedKFold, train_test_split

# ARCHITECTURE

class Chomp1d(nn.Module): # Chomp makes it look at past steps, instead of future steps.
    def __init__(self, chomp_size):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size]


class ResidualBlock(nn.Module):
    def __init__(self, n_inputs, n_outputs, dilation, kernel_size, dropout):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        
        self.conv1 = nn.Conv1d(n_inputs, n_outputs, kernel_size,
                                           padding=padding, dilation=dilation)
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(n_outputs, n_outputs, kernel_size,
                                           padding=padding, dilation=dilation)

        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.net = nn.Sequential(self.conv1, self.chomp1, self.relu1, self.dropout1,
                                 self.conv2, self.chomp2, self.relu2, self.dropout2)
        
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)

class TCN(nn.Module):
    def __init__(self, num_inputs, hidden_dim, num_levels, kernel_size=3, dropout=0.2):
        super().__init__()
        layers = []
        for i in range(num_levels):
            in_channels = num_inputs if i == 0 else hidden_dim
            layers.append(ResidualBlock(in_channels, hidden_dim, 2**i, kernel_size, dropout))
        
        self.network = nn.Sequential(*layers)
        self.classifier = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        # x: [Batch, Features, Time]
        y = self.network(x)
        # Instead of pooling, just take the LAST  step (most recent info)
        return self.classifier(y[:, :, -1])


# HOW TO SAMPLE DATA EFFICIENTLY

class Dataset(Dataset):
    def __init__(self, df, features, seq_length, patient_col='SUBJECT_ID'):
        """
        Full stream dataset that prevents data leakage by grouping by patient.
        Every single timestamp across all patients is included, but padded per-patient.
        """
        self.seq_length = seq_length
        self.patient_data = {}
        self.sample_mapping = [] 
        
        for patient_id, group in df.groupby(patient_col):
            raw_data = group[features].values.astype(np.float32).T # TCN shape: [Features, Time]
            
            padded_data = np.pad(raw_data, ((0, 0), (seq_length - 1, 0)), mode='constant') # pad beginning with seq length
            
            self.patient_data[patient_id] = torch.from_numpy(padded_data).share_memory_()
            
            labels_array = group['event_flag'].values.astype(np.float32)

            for local_idx, label in enumerate(labels_array):
                self.sample_mapping.append((patient_id, local_idx, label)) # store mapping

    def __len__(self):
        return len(self.sample_mapping)

    def __getitem__(self, i):
        patient_id, local_idx, label = self.sample_mapping[i]
        
        window = self.patient_data[patient_id][:, local_idx : local_idx + self.seq_length]
        
        return window, torch.tensor([label], dtype=torch.float32)
        
class BiasedDataset(Dataset):
    def __init__(self, df, features, seq_length, num_neg_windows=66, patient_col='SUBJECT_ID', random_seed=42):

        self.seq_length = seq_length
        self.patient_data = {}
        self.samples = []
        
        rng = np.random.RandomState(random_seed)

        for patient_id, group in df.groupby(patient_col):
            raw_data = group[features].values.astype(np.float32).T
            padded_data = np.pad(raw_data, ((0, 0), (seq_length - 1, 0)), mode='constant')            
            self.patient_data[patient_id] = torch.from_numpy(padded_data).share_memory_()
            
            labels_array = group['event_flag'].values.astype(np.float32)

            if labels_array.any(): # if they had sepsis
                target_indices = np.where(labels_array == 1)[0] # get event indices
            else: # else take random
                total_windows = len(labels_array)
                if total_windows <= num_neg_windows:
                    target_indices = np.arange(total_windows)
                else:
                    target_indices = rng.choice(total_windows, num_neg_windows, replace=False)

            for idx in target_indices:
                self.samples.append((patient_id, idx, labels_array[idx]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        patient_id, idx, label = self.samples[i]
        
        window = self.patient_data[patient_id][:, idx : idx + self.seq_length]
        
        return window, torch.tensor([label], dtype=torch.float32)

# TCN SETUP

def calc_levels(seq_length, kernel_size):
    """Minimum levels needed so the receptive field covers the full window."""
    numerator   = seq_length - 1
    denominator = 2 * (kernel_size - 1)          # one conv per block
    return max(1, int(np.ceil(np.log2((numerator / denominator) + 1))))

class TCNWrapper:
    def __init__(self, input_dim, seq_length, hidden_dim, lr=0.0005, weight_decay=0.4,
                 epochs=10, batch_size=8,
                 kernel_size=5, dropout=0.3, pos_weight=10.0, tqdm=False):
        
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

        self.scaler     = StandardScaler()
        self.seq_length = seq_length
        self.batch_size = batch_size
        self.epochs     = epochs
        self.tqdm       = tqdm
        levels = calc_levels(seq_length, kernel_size)

        self.model = TCN(
            input_dim, hidden_dim,
            num_levels=levels,
            kernel_size=kernel_size,
            dropout=dropout
        ).to(self.device)
        
        self.optimizer  = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        self.criterion  = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]).to(self.device))
        
    def train(self, df, features):
        ds     = Dataset(df, features, self.seq_length)
        # ds     = Dataset(df, features, self.seq_length, 66)

        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True, num_workers=4, pin_memory=True, persistent_workers=True)

        self.model.train()
        for epoch in tqdm(range(self.epochs), desc="Training", disable=not self.tqdm):
            for batch_X, batch_y in tqdm(loader, desc="Batch",
                                          disable=not self.tqdm, leave=False):
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                self.optimizer.zero_grad()
                loss = self.criterion(self.model(batch_X), batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()

    def predict_proba(self, df, features):
        self.model.eval()
        ds = Dataset(df, features, self.seq_length)
        loader = DataLoader(ds, batch_size=self.batch_size * 2, shuffle=False)
    
        probs = []
        labels = []
        with torch.no_grad():
            for batch_X, batch_y in tqdm(loader, desc="Predicting", disable=not self.tqdm):
                logits = self.model(batch_X.to(self.device))
                probs.append(torch.sigmoid(logits).cpu().numpy())
                labels.append(batch_y.numpy())
    
        if not probs:
            return np.array([]), np.array([])
    
        probs_array = np.vstack(probs)
        return np.hstack([1 - probs_array, probs_array]), np.vstack(labels).flatten()


# EVALUATION AND OPTIMIZATION

def evaluate_model(wrapper, test_df, features):
    probs_raw, y_true = wrapper.predict_proba(test_df, features)

    fpr, tpr, _ = roc_curve(y_true, probs_raw[:, 1])
    roc_auc     = auc(fpr, tpr)

    precision, recall, _ = precision_recall_curve(y_true, probs_raw[:, 1])
    prc_auc = auc(recall, precision)


    return {'aucroc': roc_auc, 'aucprc': prc_auc}

import gc
def objective(trial, train_df, val_df, features, seq_length):
    lr          = trial.suggest_float('lr', 1e-4, 1e-3, log=True)
    kernel_size = trial.suggest_int('kernel_size', 3, 5)            # filter size
    # num_levels  = trial.suggest_int('num_levels', 3, 5)             # residual blocks
    batch_size  = trial.suggest_categorical('batch_size', [64, 128, 256])
    h_dim       = trial.suggest_int('hidden_dim', 20, 200)          # hidden layers
    weight_decay= trial.suggest_float('weight_decay', 0.1, 0.3)
    
    dropout     = trial.suggest_float('dropout', 0.1, 0.5)

    wrapper = TCNWrapper(
        len(features), seq_length, h_dim,
        lr=lr, weight_decay=weight_decay, epochs=3,
        kernel_size=kernel_size,
        dropout=dropout,
        batch_size=batch_size, 
        tqdm=False
    )
    wrapper.train(train_df, features)
    result = evaluate_model(wrapper, val_df, features)
    aucroc = result['aucroc']
    if np.isnan(aucroc):
        raise optuna.exceptions.TrialPruned()
    return aucroc

def learn(merged_df, train_df, val_df, features, seed, seq_length):

    study = optuna.create_study(direction='maximize')
    study.optimize(
        lambda t: objective(t, train_df, val_df, features, seq_length),
        n_trials=3
    )

    best = study.best_params


    final_model = TCNWrapper(
        len(features), 
        seq_length,           # Using fixed seq_length
        best['hidden_dim'],
        lr           = best['lr'],
        weight_decay = best['weight_decay'],
        kernel_size  = best['kernel_size'],
        dropout      = best['dropout'],
        batch_size   = best['batch_size'],
        epochs=10
    )
    final_model.train(pd.concat([train_df, val_df]), features)
    return final_model
    
# def runkfold_with_po(merged_df, seed, drop_cols, window_size):
#     subject_labels = merged_df.groupby('SUBJECT_ID')['event_flag'].max()
#     subjects = subject_labels.index.values
#     labels = subject_labels.values

#     features = [col for col in merged_df.columns if col not in drop_cols]
#     merged_df = merged_df.copy()
#     merged_df[features] = merged_df[features].astype('float32')

#     skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
#     fold_metrics = []

#     for fold, (train_idx, test_idx) in enumerate(skf.split(subjects, labels)):
#         print(f"\n--- Fold {fold + 1} (Window: {window_size}) ---")
#         train_subs = subjects[train_idx]

#         train_subs_p, val_subs = train_test_split(
#             train_subs, test_size=0.2, random_state=seed, stratify=labels[train_idx]
#         )

#         train_df = merged_df[merged_df['SUBJECT_ID'].isin(train_subs_p)].copy()
#         val_df   = merged_df[merged_df['SUBJECT_ID'].isin(val_subs)].copy()
#         test_df  = merged_df[merged_df['SUBJECT_ID'].isin(subjects[test_idx])].copy()

#         scaler = StandardScaler()
#         train_df[features] = scaler.fit_transform(train_df[features].fillna(0))
#         val_df[features]   = scaler.transform(val_df[features].fillna(0))
#         test_df[features]  = scaler.transform(test_df[features].fillna(0))

#         pos = train_df['event_flag'].sum()
#         neg = len(train_df) - pos
#         pos_weight = neg / pos if pos > 0 else 1.0

#         # Fixed: removed merged_df argument
#         best_model = learn(train_df, val_df, features, seed, seq_length=window_size, pos_weight=pos_weight)

#         # Fixed: build test_ds and use predict_proba_with_ds
#         test_ds = Dataset(test_df, features, window_size)
#         metrics = evaluate_model(best_model, test_ds)
#         del test_ds

#         print(f"Fold {fold+1} Metrics: {metrics}")
#         fold_metrics.append(metrics)

#         gc.collect()
#         if torch.backends.mps.is_available():
#             torch.mps.empty_cache()

#     aucrocs = [m['aucroc'] for m in fold_metrics]
#     aucprcs = [m['aucprc'] for m in fold_metrics]

#     print("-" * 30)
#     print(f"Average CV AUCROC: {np.mean(aucrocs):.4f} ± {np.std(aucrocs):.4f}")
#     print(f"Average CV AUCPRC: {np.mean(aucprcs):.4f} ± {np.std(aucprcs):.4f}")
#     print("-" * 30)

#     return np.mean(aucrocs), np.mean(aucprcs)

def runkfold_with_po(merged_df, seed, features, window_size): # Added window_size
    subject_labels = merged_df.groupby('SUBJECT_ID')['event_flag'].max()
    subjects = subject_labels.index.values    
    labels = subject_labels.values
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    fold_metrics = []
    
    for fold, (train_idx, test_idx) in enumerate(skf.split(subjects, labels)):
        print(f"\n--- Processing Fold {fold + 1} (Window size: {window_size}) ---")
        train_subs = subjects[train_idx]
        
        train_subs_p, val_subs = train_test_split(
            train_subs, test_size=0.2, random_state=seed, stratify=labels[train_idx]
        )

        train_df = merged_df[merged_df['SUBJECT_ID'].isin(train_subs_p)]
        val_df   = merged_df[merged_df['SUBJECT_ID'].isin(val_subs)]
        test_df = merged_df[merged_df['SUBJECT_ID'].isin(subjects[test_idx])]


        scaler = StandardScaler()

        train_df.loc[:, features] = scaler.fit_transform(train_df[features].fillna(0))
        val_df.loc[:, features]   = scaler.transform(val_df[features].fillna(0))
        test_df.loc[:, features]  = scaler.transform(test_df[features].fillna(0))


        pos = train_df['event_flag'].sum()
        neg = len(train_df) - pos
        pos_weight = neg / pos if pos > 0 else 1.0
        
        best_model = learn(merged_df, train_df, val_df, features, seed, seq_length=window_size)
        
        metrics = evaluate_model(best_model, test_df, features)
        
        print(f"Fold {fold+1} Metrics: {metrics}")
        fold_metrics.append(metrics)
    
    aucrocs = [m['aucroc'] for m in fold_metrics]
    aucprcs = [m['aucprc'] for m in fold_metrics]
    
    print("-" * 30)
    print(f"Average CV AUCROC: {np.mean(aucrocs):.4f} ± {np.std(aucrocs):.4f}")
    print(f"Average CV AUCPRC: {np.mean(aucprcs):.4f} ± {np.std(aucprcs):.4f}")
    print("-" * 30)

    return np.mean(aucrocs), np.mean(aucprcs)