import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from tqdm import tqdm
from joblib import Parallel, delayed
from tqdm import tqdm
import gc

from python import xgboost_model
from python import logisticregression_model as lr_model

class OutlierDetection:
    def __init__(self, windows_per_hour, min_baseline_windows, update_every_windows, max_history_windows):
        self.windows_per_hour = windows_per_hour
        self.min_baseline_windows = min_baseline_windows 
        self.update_every_windows = update_every_windows
        self.max_history_windows = max_history_windows
        

    def fill_missing_values(self, df: pd.DataFrame, features: list[str]) -> np.ndarray:
        filled = (
            df.groupby('SUBJECT_ID')[features]
              .transform(lambda x: x.ffill())
              .fillna(0)   # fallback: entire column NaN for this patient
        )
        return filled.values

    def score_patient_outlier(self, start: int, end: int, feature_matrix: np.ndarray) -> tuple[int, int, np.ndarray]:

        X_patient  = feature_matrix[start:end]
        n_windows  = len(X_patient)
        scores     = np.full(n_windows, np.nan)
    
        iso = IsolationForest(n_estimators=50, random_state=42, n_jobs=1)
    
        for t in range(self.min_baseline_windows, n_windows, self.update_every_windows):
    
            history_start = max(0, t - self.max_history_windows)
            history       = X_patient[history_start:t]  
    
            chunk_end     = min(t + self.update_every_windows, n_windows)
            chunk         = X_patient[t:chunk_end]    
    
            iso.fit(history)
            scores[t:chunk_end] = -iso.decision_function(chunk)  
    
        return start, end, scores

    def add_anomaly_scores(self, df: pd.DataFrame, features: list[str], n_jobs: int = -1) -> pd.DataFrame:
        df = (df.sort_values(['SUBJECT_ID', 'window_end_time'])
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

class Z_Score:
    def __init__(self, max_history_windows):
        self.max_history_windows = max_history_windows

    def score_patient_z(self, df, features_to_roll):
        df['window_start_time'] = pd.to_datetime(df['window_start_time'], format='mixed')
        df = df.sort_values(['SUBJECT_ID', 'window_start_time'])
        df = df.set_index('window_start_time')
        
        new_cols = {}
        for col in features_to_roll:
            window = self.max_history_windows
            rolling_group = df.groupby('SUBJECT_ID')[col].rolling(window=self.max_history_windows, min_periods=1)
            
            r_mean = rolling_group.mean().reset_index(level=0, drop=True).shift(1)
            r_std = rolling_group.std().reset_index(level=0, drop=True).shift(1)
            diff = (df[col] - r_mean)

            new_cols[f"{col}_z_diff_{window}"] = (diff / (r_std + 1e-6)).astype('float32')

            # new_cols[f"{col}_mean_{window}"] = r_mean.astype('float32')
            # new_cols[f"{col}_std_{window}"] = r_std.astype('float32')
            
            # Dynamically naming the column so you know what history length was used
            
        df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
        return df.reset_index()
    
    def construct_rolling_features_batched_z(self, df, features_to_roll, batch_size=100):
        float_cols = df.select_dtypes(include=['float64']).columns
        df[float_cols] = df[float_cols].astype('float32')
        
        all_subjects = df['SUBJECT_ID'].unique()
        final_parts = []
        
        for i in tqdm(range(0, len(all_subjects), batch_size), desc="Batches (Z_Score)"):
            subset_ids = all_subjects[i : i + batch_size]
            chunk = df[df['SUBJECT_ID'].isin(subset_ids)].copy()
            
            processed_chunk = self.score_patient_z(chunk, features_to_roll)
            final_parts.append(processed_chunk)
            gc.collect()
            
        return pd.concat(final_parts, axis=0).reset_index(drop=True)    

class Ranking:

    def __init__(self, max_history_windows):
        self.max_history_windows = max_history_windows

    def score_patient_ranking(self, df, features_to_roll):
        df['window_start_time'] = pd.to_datetime(df['window_start_time'], format='mixed')
        df = df.sort_values(['SUBJECT_ID', 'window_start_time'])
        df = df.set_index('window_start_time')
        
        new_cols = {}
        for col in features_to_roll:
            subject_group = df.groupby('SUBJECT_ID')[col]
            
            # Using the integer 'max_history_windows' here
            rolling_rank = (
                subject_group.rolling(window=self.max_history_windows, min_periods=0)
                .rank(pct=True)
                .reset_index(level=0, drop=True)
                .shift(1)
            )
            
            # Dynamically naming the column so you know what history length was used
            new_cols[f"{col}_rolling_rank_{self.max_history_windows}w"] = rolling_rank
            
        df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
        return df.reset_index()
    
    def construct_rolling_features_batched(self, df, features_to_roll, batch_size=1):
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
    def __init__(self, df, windows_per_hour, min_baseline_windows, update_every_windows, max_history_windows, method):
        self.df = df
        self.windows_per_hour = windows_per_hour
        self.min_baseline_windows = min_baseline_windows # minimum windows to start scoring
        self.update_every_windows = update_every_windows
        self.max_history_windows = max_history_windows # how far to look back
        self.method = method

    def get_hourly_averages(self, df, datetime_col='window_end_time'):
        df[datetime_col] = pd.to_datetime(df[datetime_col], format='mixed')
        
        numeric_cols = df.select_dtypes(include='number').columns.tolist()
        
        agg_rules = {col: 'mean' for col in numeric_cols}
        if 'event_flag' in df.columns:
            agg_rules['event_flag'] = 'last'
    
        hourly_df = df.groupby([
            'SUBJECT_ID', 
            pd.Grouper(key=datetime_col, freq='1h')
        ]).agg(agg_rules)
    
        hourly_df = hourly_df.drop(columns=['SUBJECT_ID'])
    
        return hourly_df.reset_index()

    def process(self):
        exclude_cols = ['SUBJECT_ID', 'window_start_time', 'window_end_time', 
                        'event_time', 'time_to_next_event', 'event_flag', 
                        'segment_name', 'age', 'ADMITTIME', 'DBSOURCE']
        
        features_to_roll = [c for c in self.df.columns if c not in exclude_cols]

        if self.method == 'OutlierDetection':
            od = OutlierDetection(
                self.windows_per_hour, 
                self.min_baseline_windows, 
                self.update_every_windows, 
                self.max_history_windows
            )
            self.df = od.add_anomaly_scores(self.df, features_to_roll)
            
        elif self.method == 'Ranking':
            rk = Ranking(self.max_history_windows) 
            self.df = rk.construct_rolling_features_batched(self.df, features_to_roll)

        elif self.method == 'Z_Score':
            print('Z')
            z = Z_Score(self.max_history_windows) 
            self.df = z.construct_rolling_features_batched_z(self.df, features_to_roll)

        elif self.method == 'All':
            print('All')
            od = OutlierDetection(
                self.windows_per_hour, 
                self.min_baseline_windows, 
                self.update_every_windows, 
                self.max_history_windows
            )
            self.df = od.add_anomaly_scores(self.df, features_to_roll)
            
            rk = Ranking(self.max_history_windows) 
            self.df = rk.construct_rolling_features_batched(self.df, features_to_roll)

            z = Z_Score(self.max_history_windows)
            self.df = z.construct_rolling_features_batched_z(self.df, features_to_roll)

        self.df = self.get_hourly_averages(self.df)

        return self.df

