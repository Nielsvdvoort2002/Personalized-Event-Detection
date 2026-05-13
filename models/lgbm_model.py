import lightgbm as lgb
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score, f1_score, roc_curve, auc
import matplotlib.pyplot as plt

class LGBM:
    def __init__(self, **params):
        # Initialize the LightGBM Classifier
        self.model = lgb.LGBMClassifier(**params)

    def train(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)

    def plotFeatureImportance(self, importance_type='split', top_n=20):
        """
        importance_type: 'split' (how many times a feature is used) 
        or 'gain' (total gains of splits which use the feature)
        """
        lgb.plot_importance(self.model, importance_type=importance_type, max_num_features=top_n)
        plt.title(f"LGBM Feature Importance ({importance_type})")
        plt.show()

    def evaluate(self, X, y, plot_cm=False):
        preds = self.model.predict(X)
        accuracy = accuracy_score(y, preds)
        f1 = f1_score(y, preds)

        cm = confusion_matrix(y, preds)
        tn, fp, fn, tp = cm.ravel()
    
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            
        if plot_cm:
            disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=self.model.classes_)
            disp.plot(cmap=plt.cm.Greens) # Using Greens to distinguish from XGBoost's Blues
            plt.title("LGBM Confusion Matrix")
            plt.show()
    
        return {
            'accuracy': accuracy,
            'f1': f1,
            'sensitivity': sensitivity,
            'specificity': specificity,
            'precision': precision
        }

    def plotROC(self, X, y):
        y_score = self.model.predict_proba(X)[:, 1]
        fpr, tpr, thresholds = roc_curve(y, y_score)
        roc_auc = auc(fpr, tpr)
    
        plt.figure(figsize=(8, 6))
        plt.plot(
            fpr, 
            tpr, 
            color='forestgreen', 
            lw=2, 
            label=f'LGBM (AUC = {roc_auc:.4f})'
        )
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--') # Diagonal baseline
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate (1 - Specificity)')
        plt.ylabel('True Positive Rate (Sensitivity)')
        plt.title('LGBM ROC Curve')
        plt.legend(loc="lower right")
        plt.grid(True)
        plt.show() 
        
        return roc_auc