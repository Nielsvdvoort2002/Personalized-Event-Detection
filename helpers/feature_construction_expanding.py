import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from tqdm import tqdm
from joblib import Parallel, delayed
import gc

from python import xgboost_model
from python import logisticregression_model as lr_model

class OutlierDetection:
    def __init__(self, windows_per_hour, max_history_windows):
        self.windows_per_hour = windows_per_hour
        # Kept for signature compatibility, but unused since we no longer update/retrain
        # Now acts as the fixed length of the baseline window
        self.max_history_windows = max_history_windows 

    def fill_missing_values(self, df: pd.DataFrame, features: list[str]) -> np.ndarray:
        filled = (
            df.groupby('SUBJECT_ID')[features]
              .transform(lambda x: x.ffill().fillna(x.median()))
              .fillna(0)   # fallback: entire column NaN for this patient
        )
        return filled.values

    def score_patient_outlier(self, start: int, end: int, feature_matrix: np.ndarray) -> tuple[int, int, np.ndarray]:
        X_patient = feature_matrix[start:end]
        n_windows = len(X_patient)
        scores = np.full(n_windows, np.nan)
        
        baseline_length = min(self.max_history_windows, n_windows - 1)
        
        if baseline_length < 1 or n_windows <= baseline_length:
            return start, end, scores
            
        iso = IsolationForest(n_estimators=50, random_state=42, n_jobs=1)
    
        # Determine actual baseline length (bounded by max_history_windows or available data)
        baseline_length = min(self.max_history_windows, n_windows - 1)
        
        baseline_data = X_patient[:baseline_length]
        evaluation_data = X_patient[baseline_length:]
        
        # FIT ONCE on the established baseline
        iso.fit(baseline_data)
        
        # SCORE the rest of the patient's stay without retraining
        scores[baseline_length:] = -iso.decision_function(evaluation_data)  
    
        return start, end, scores

    def add_anomaly_scores(self, df: pd.DataFrame, features: list[str], n_jobs: int = -1) -> pd.DataFrame:
        df = (df.sort_values(['SUBJECT_ID', 'window_start_time'])
                .reset_index(drop=True))
    
        feature_matrix = self.fill_missing_values(df, features)
    
        subject_ids = df['SUBJECT_ID'].values
        unique_pats, pat_starts = np.unique(subject_ids, return_index=True)
        pat_ends = np.append(pat_starts[1:], len(df))
    
        results = Parallel(n_jobs=n_jobs)(
            delayed(self.score_patient_outlier)(start, end, feature_matrix)
            for start, end in tqdm(
                zip(pat_starts, pat_ends),
                total=len(unique_pats),
                desc="Scoring patients"
            )
        )
    
        all_scores = np.full(len(df), np.nan)
        for start, end, patient_scores in results:
            all_scores[start:end] = patient_scores
    
        df['personal_anomaly_score'] = all_scores.astype('float32')
        return df


class Ranking:
    def __init__(self, max_history_windows):
        # Now acts as the minimum periods required before generating a rank
        self.max_history_windows = max_history_windows

    def score_patient_ranking(self, df, features_to_roll):
        df['window_start_time'] = pd.to_datetime(df['window_start_time'], format='mixed')
        df = df.sort_values(['SUBJECT_ID', 'window_start_time'])
        
        processed_parts = []
        
        for subject_id, group in df.groupby('SUBJECT_ID'):
            group = group.sort_values('window_start_time')
            # 1. Create a dictionary to hold all new rank arrays
            new_ranks_dict = {}
            
            for col in features_to_roll:
                series = group[col].values
                n_total = len(series)
                ranks = np.full(n_total, np.nan)
                
                if n_total > self.max_history_windows:
                    baseline_dist = series[:self.max_history_windows]
                    baseline_dist = baseline_dist[~np.isnan(baseline_dist)]
                    
                    if len(baseline_dist) > 0:
                        sorted_baseline = np.sort(baseline_dist)
                        future_values = series[self.max_history_windows:]
                        
                        future_ranks = np.searchsorted(sorted_baseline, future_values, side='left') / len(baseline_dist)
                        ranks[self.max_history_windows:] = future_ranks
                
                new_ranks_dict[f"{col}_vs_baseline_rank"] = ranks
            
            # 2. Convert the dict to a DataFrame and concat ONCE to the group
            ranks_df = pd.DataFrame(new_ranks_dict, index=group.index)
            group = pd.concat([group, ranks_df], axis=1)
            
            processed_parts.append(group)
            
        return pd.concat(processed_parts, axis=0)
    
    def construct_rolling_features_batched(self, df, features_to_roll, batch_size=100):
        float_cols = df.select_dtypes(include=['float64']).columns
        df[float_cols] = df[float_cols].astype('float32')
        
        all_subjects = df['SUBJECT_ID'].unique()
        final_parts = []
        
        for i in tqdm(range(0, len(all_subjects), batch_size), desc="Batches (Ranking)"):
            subset_ids = all_subjects[i : i + batch_size]
            chunk = df[df['SUBJECT_ID'].isin(subset_ids)].copy()
            
            processed_chunk = self.score_patient_ranking(chunk, features_to_roll)
            final_parts.append(processed_chunk)
            gc.collect()
            
        return pd.concat(final_parts, axis=0).reset_index(drop=True)
    

class FeatureConstruction:
    def __init__(self, df, windows_per_hour, max_history_windows, method='OutlierDetection'):
        self.df = df.copy()
        self.windows_per_hour = windows_per_hour
        self.max_history_windows = max_history_windows 
        self.method = method

    def get_hourly_averages(self, df, datetime_col='window_end_time'):
        df[datetime_col] = pd.to_datetime(df[datetime_col], format='mixed')
        
        numeric_cols = df.select_dtypes(include='number').columns.tolist()
        
        agg_rules = {col: 'mean' for col in numeric_cols}
        if 'event_flag' in df.columns:
            agg_rules['event_flag'] = 'last'
    
        hourly_df = df.groupby([
            'SUBJECT_ID', 
            pd.Grouper(key=datetime_col, freq='1H')
        ]).agg(agg_rules)
    
        hourly_df = hourly_df.drop(columns=['SUBJECT_ID'])
    
        return hourly_df.reset_index()

    def run(self):
        exclude_cols = ['SUBJECT_ID', 'window_start_time', 'window_end_time', 
                        'event_time', 'time_to_next_event', 'event_flag', 
                        'segment_name', 'age', 'ADMITTIME', 'DBSOURCE']
        
        features_to_roll = [c for c in self.df.columns if c not in exclude_cols]

        if self.method == 'OutlierDetection':
            od = OutlierDetection(
                self.windows_per_hour, 
                self.max_history_windows
            )
            self.df = od.add_anomaly_scores(self.df, features_to_roll)
            
            rank_col = [c for c in self.df.columns if 'personal_anomaly_score' in c][0]
            self.df = self.df[self.df[rank_col].notna()].copy()
            
        elif self.method == 'Ranking':
            rk = Ranking(self.max_history_windows) 
            self.df = rk.construct_rolling_features_batched(self.df, features_to_roll)
            
            rank_cols = [c for c in self.df.columns if '_vs_baseline_rank' in c]
            
            if rank_cols:
                self.df = self.df[self.df[rank_cols[0]].notna()].copy()

        elif self.method == 'Baseline':
            self.df = self.df.sort_values(['SUBJECT_ID', 'window_start_time'])
            self.df = self.df.groupby('SUBJECT_ID').apply(
                lambda x: x.iloc[self.max_history_windows:]
            ).reset_index(drop=True)

        self.df = self.get_hourly_averages(self.df)

        res1, res2 = [], []
        drop_cols = ['event_flag', 'SUBJECT_ID', 'window_end_time'] 
        
        print(f"Running K-Fold evaluation using method: {self.method} (XGBoost)...")
        for seed in range(42, 47):
            print(f"--> Seed {seed}")
            roc, prc = xgboost_model.runkfold_with_po(self.df, seed, drop_cols)
            res1.append(roc)
            res2.append(prc)

        res3, res4 = [], []
        
        print(f"Running K-Fold evaluation using method: {self.method} (Logistic Regression)...")
        for seed in range(42, 47):
            print(f"--> Seed {seed}")
            roc, prc = lr_model.runkfold_with_po(self.df, seed, drop_cols)
            res3.append(roc)
            res4.append(prc)

        return res1, res2, res3, res4