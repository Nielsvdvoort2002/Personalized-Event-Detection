import xgboost as xgb
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score, f1_score, roc_curve, auc
from sklearn.metrics import precision_recall_curve, auc, average_precision_score
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

class XGBoost:
    def __init__(self, **params):
        self.model = xgb.XGBRegressor(**params) 
        
    def train(self, X, y):
        self.model.fit(X, y)
        
    def evaluate(self, X, y):
        preds = self.model.predict(X)
        mae = np.mean(np.abs(preds - y))
        rmse = np.sqrt(np.mean((preds - y)**2))
        return {'mae': mae, 'rmse': rmse}