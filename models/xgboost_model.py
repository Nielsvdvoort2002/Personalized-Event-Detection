import xgboost as xgb
import pandas as pd
import numpy as np
import optuna
import matplotlib.pyplot as plt
from sklearn.metrics import (confusion_matrix, ConfusionMatrixDisplay, accuracy_score, 
                             f1_score, roc_curve, auc, precision_recall_curve)
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import python.xgboost_model as xm
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.impute import SimpleImputer


class XGBoost:
    def __init__(self, **params):
        self.model = xgb.XGBClassifier(**params)
        self.scaler = None # XGBoost doesn't strictly need this, but good for consistency

    def train(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)

    def getFeatureImportance(self, importance_type='gain', top_n=20):
        booster = self.model.get_booster()
        importance_dict = booster.get_score(importance_type=importance_type)
        importance_df = pd.DataFrame.from_dict(importance_dict, orient='index', columns=['score'])
        return importance_df.sort_values(by='score', ascending=False).head(top_n)

    def evaluate(self, X, y, plot_cm=False):
        preds = self.predict(X)
        y_score = self.predict_proba(X)[:, 1]
        
        cm = confusion_matrix(y, preds)
        tn, fp, fn, tp = cm.ravel()
        
        fpr, tpr, _ = roc_curve(y, y_score)
        precision, recall, _ = precision_recall_curve(y, y_score)
        
        if plot_cm:
            disp = ConfusionMatrixDisplay(confusion_matrix=cm)
            disp.plot(cmap=plt.cm.Blues)
            plt.show()

        return {
            'accuracy': accuracy_score(y, preds),
            'f1': f1_score(y, preds),
            'sensitivity': tp / (tp + fn) if (tp + fn) > 0 else 0,
            'specificity': tn / (tn + fp) if (tn + fp) > 0 else 0,
            'aucroc': auc(fpr, tpr),
            'aucprc': auc(recall, precision)
        }


def objective(trial, X_train, y_train, X_test, y_test, seed):
    num_neg = (y_train == 0).sum()
    num_pos = (y_train == 1).sum()
    actual_ratio = num_neg / num_pos
    
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 50, 300),
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'scale_pos_weight': actual_ratio,
        'random_state': seed,
        'verbosity': 0
    }
    model = XGBoost(**params)
    model.train(X_train, y_train)
    return model.evaluate(X_test, y_test)['aucroc']

def optimizeModel(X_train_partial, y_train_partial, X_val, y_val, seed):
    study = optuna.create_study(direction='maximize')
    study.optimize(lambda trial: objective(trial, X_train_partial, y_train_partial, X_val, y_val, seed), n_trials=5)
    return XGBoost(**study.best_params)

def learn(merged_df, train_subs_partial, val_subs, seed, drop_cols):
    
    train_df = merged_df[merged_df['SUBJECT_ID'].isin(train_subs_partial)]
    val_df = merged_df[merged_df['SUBJECT_ID'].isin(val_subs)]
    
    X_train_p = train_df.drop(columns=drop_cols)
    y_train_p = train_df['event_flag']
    X_val = val_df.drop(columns=drop_cols)
    y_val = val_df['event_flag']
    
    X_train_full = pd.concat([X_train_p, X_val])
    y_train_full = pd.concat([y_train_p, y_val])
    
    best_model = optimizeModel(X_train_p, y_train_p, X_val, y_val, seed)
    best_model.train(X_train_full, y_train_full)
    return best_model

def evaluate_model(best_model, merged_df, test_subs, drop_cols):
    test_df = merged_df[merged_df['SUBJECT_ID'].isin(test_subs)]
    X_test = test_df.drop(columns=drop_cols)
    y_test = test_df['event_flag']
    
    return best_model.evaluate(X_test, y_test)

def runkfold_with_po(merged_df, seed, drop_cols):
    subject_labels = merged_df.groupby('SUBJECT_ID')['event_flag'].max()
    subjects = subject_labels.index.values
    labels = subject_labels.values
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    fold_metrics = []
    fold_models = []      # ADD THIS
    fold_test_dfs = []    # ADD THIS
    
    for fold, (train_idx, test_idx) in enumerate(skf.split(subjects, labels)):
        print(f"--- Processing Fold {fold + 1} ---")
        train_subs = subjects[train_idx]
        test_subs = subjects[test_idx]
        train_subs_partial, val_subs = train_test_split(
            train_subs, test_size=0.1, random_state=seed, stratify=labels[train_idx]
        )
        best_model = xm.learn(merged_df, train_subs_partial, val_subs, seed, drop_cols)
        metrics = xm.evaluate_model(best_model, merged_df, test_subs, drop_cols)
        
        # ADD THESE TWO LINES
        fold_models.append(best_model)
        fold_test_dfs.append(merged_df[merged_df['SUBJECT_ID'].isin(test_subs)])
        
        fold_metrics.append(metrics)

    aucrocs = [m['aucroc'] for m in fold_metrics]
    aucprcs = [m['aucprc'] for m in fold_metrics]
    print(f"Average CV AUCROC: {np.mean(aucrocs):.4f} ± {np.std(aucrocs):.4f}")
    print(f"Average CV AUCPRC: {np.mean(aucprcs):.4f} ± {np.std(aucprcs):.4f}")

    return np.mean(aucrocs), np.mean(aucprcs), fold_models, fold_test_dfs  # ADD RETURN