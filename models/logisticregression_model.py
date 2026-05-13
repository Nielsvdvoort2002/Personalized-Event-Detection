import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.metrics import (confusion_matrix, ConfusionMatrixDisplay, accuracy_score, 
                             f1_score, roc_curve, auc, precision_recall_curve)
from sklearn.preprocessing import StandardScaler
import optuna
from sklearn.model_selection import train_test_split, StratifiedKFold
import python.logisticregression_model as lr

class LogisticRegModel:
    def __init__(self, **params):
        # Defaulting max_iter to 1000 to ensure convergence
        if 'max_iter' not in params:
            params['max_iter'] = 1000
        self.model = LogisticRegression(**params)
        self.imputer = None
        self.scaler = None

    def train(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)

    def getFeatureImportance(self, top_n=20):
        """
        In Logistic Regression, 'importance' is represented by the absolute 
        value of the coefficients.
        """
        # Get coefficients (using [0] because it's a 2D array for binary classification)
        importance = self.model.coef_[0]
        feature_names = self.model.feature_names_in_
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'coefficient': importance,
            'abs_importance': np.abs(importance)
        })
        
        # Sort by absolute value to show most influential features
        return importance_df.sort_values(by='abs_importance', ascending=False).head(top_n)
        
    def scaleData(self, X_train, X_test):
        # Initialize imputer and scaler
        self.imputer = SimpleImputer(strategy='median')
        self.scaler = StandardScaler()
        
        # 1. Fit and transform the imputer
        # SimpleImputer might drop columns if they are all NaNs
        X_train_imputed = self.imputer.fit_transform(X_train)
        X_test_imputed = self.imputer.transform(X_test)
        
        # 2. Get the names of the features that were kept
        # This is the critical fix: use get_feature_names_out()
        feature_names = self.imputer.get_feature_names_out()
        
        # 3. Fit and transform the scaler, then wrap in DataFrame
        X_train_scaled = pd.DataFrame(
            self.scaler.fit_transform(X_train_imputed), 
            columns=feature_names, 
            index=X_train.index
        )
        X_test_scaled = pd.DataFrame(
            self.scaler.transform(X_test_imputed), 
            columns=feature_names, 
            index=X_test.index
        )
    
        return X_train_scaled, X_test_scaled, self.scaler
        
    def evaluate(self, X, y, plot_cm=False):
        preds = self.model.predict(X)
        y_score = self.model.predict_proba(X)[:, 1]
        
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

    def plotROC(self, X, y):
        y_score = self.model.predict_proba(X)[:, 1]
        fpr, tpr, _ = roc_curve(y, y_score)
        roc_auc = auc(fpr, tpr)

        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, label=f'Logistic Regression (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], 'k--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve')
        plt.legend()
        plt.grid(True)
        plt.show()
        return roc_auc

def objective(trial, X_train, y_train, X_test, y_test):
    # Hyperparameters specific to Logistic Regression
    params = {
        'C': trial.suggest_float('C', 1e-4, 10.0, log=True), # Regularization strength
        'penalty': trial.suggest_categorical('penalty', ['l2']), # 'l1' requires 'liblinear' or 'saga' solver
        'solver': 'lbfgs', 
        'max_iter': 2000,
        'class_weight': trial.suggest_categorical('class_weight', [None, 'balanced'])
    }

    model = LogisticRegModel(**params)
    
    X_train_scaled, X_test_scaled, _ = model.scaleData(X_train, X_test)
    
    model.train(X_train_scaled, y_train)
    
    metrics = model.evaluate(X_test_scaled, y_test)
    return metrics['aucroc'] 

def optimizeModel(X_train_partial, y_train_partial, X_val, y_val):
    study = optuna.create_study(direction='maximize')
    study.optimize(lambda trial: objective(trial, X_train_partial, y_train_partial, X_val, y_val), n_trials=5)
    
    # Return a model initialized with the best found parameters
    return LogisticRegModel(**study.best_params)

def learn(merged_df, train_subs_partial, val_subs, seed, drop_cols):

    train_df_p = merged_df[merged_df['SUBJECT_ID'].isin(train_subs_partial)]
    val_df = merged_df[merged_df['SUBJECT_ID'].isin(val_subs)]

    X_train_p = train_df_p.drop(columns=drop_cols)
    y_train_p = train_df_p['event_flag']
    X_val = val_df.drop(columns=drop_cols)
    y_val = val_df['event_flag']

    X_train_full = pd.concat([X_train_p, X_val])
    y_train_full = pd.concat([y_train_p, y_val])

    # 1. Optimize (Optuna uses the internal scaleData logic)
    best_model = optimizeModel(X_train_p, y_train_p, X_val, y_val)
    
    # 2. Prepare the FULL training data
    # Passing X_train_full twice here fits the imputer/scaler on the entire training set
    X_train_final, _, _ = best_model.scaleData(X_train_full, X_train_full)
    
    # 3. Final Train
    best_model.train(X_train_final, y_train_full)

    return best_model

def evaluate(best_model, merged_df, test_subs, drop_cols):
    test_df = merged_df[merged_df['SUBJECT_ID'].isin(test_subs)]
    X_test = test_df.drop(columns=drop_cols)
    y_test = test_df['event_flag']
    
    X_test_imputed = best_model.imputer.transform(X_test)
    
    # Use the imputer's output columns here too
    feature_names = best_model.imputer.get_feature_names_out()
    
    X_test_scaled = pd.DataFrame(
        best_model.scaler.transform(X_test_imputed), 
        columns=feature_names, 
        index=X_test.index
    )
    
    return best_model.evaluate(X_test_scaled, y_test)

def runkfold_with_po(merged_df, seed, drop_cols):
    subject_labels = merged_df.groupby('SUBJECT_ID')['event_flag'].max()
    subjects = subject_labels.index.values
    labels = subject_labels.values
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    fold_metrics = []
    
    for fold, (train_idx, test_idx) in enumerate(skf.split(subjects, labels)):
        print(f"--- Processing Fold {fold + 1} ---")

        train_subs = subjects[train_idx]
        test_subs = subjects[test_idx]

        train_subs_partial, val_subs = train_test_split(
            train_subs, 
            test_size=0.1, 
            random_state=seed, 
            stratify=labels[train_idx]
        )
    
        best_model = lr.learn(merged_df, train_subs_partial, val_subs, seed, drop_cols)
        metrics = lr.evaluate(best_model, merged_df, test_subs, drop_cols)
        
        importance = best_model.getFeatureImportance()
        print(f"Top 5 Features (Fold {fold+1}):\n", importance.head(5))
        print(f"Fold {fold+1} Metrics: {metrics}")
        
        fold_metrics.append(metrics)
    
    aucrocs = [m['aucroc'] for m in fold_metrics]
    aucprcs = [m['aucprc'] for m in fold_metrics]
    
    print("-" * 30)
    print(f"Average CV AUCROC: {np.mean(aucrocs):.4f} ± {np.std(aucrocs):.4f}")
    print(f"Average CV AUCPRC: {np.mean(aucprcs):.4f} ± {np.std(aucprcs):.4f}")
    print("-" * 30)

    return np.mean(aucrocs), np.mean(aucprcs)