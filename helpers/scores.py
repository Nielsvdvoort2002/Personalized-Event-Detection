import pandas as pd
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score, f1_score, roc_curve, auc
import matplotlib.pyplot as plt

# This file contains functions for computing CART, MEWS, AgeMEWS and an attempt at creating a personalized IMEWS

def calculateCART(rr=None, hr=None, dias_bp=None, age=None):
    points = 0
    if rr is not None:
        if rr < 21:
            points += 0
        elif 21 <= rr <= 23:
            points += 8
        elif 24 <= rr <= 25:
            points += 12
        elif 26 <= rr <= 29:
            points += 15
        elif rr > 29:
            points += 22
    if hr is not None:
        if hr < 110:
            points += 0
        elif 110 <= hr <= 139:
            points += 4
        elif hr > 139:
            points += 13
    if dias_bp is not None:
        if dias_bp > 49:
            points += 0
        elif 40 <= dias_bp <= 49:
            points += 4
        elif 35 <= dias_bp <= 39:
            points += 6
        elif dias_bp < 35:
            points += 13
    if age is not None:
        if age < 55:
            points += 0
        elif 55 <= age <= 69:
            points += 4
        elif age > 69:
            points += 9

    return points
            
def calculateMEWS(sys_bp=None, hr=None, rr=None, temp=None, GCS=None):
    points = 0
    if sys_bp is not None:
        if sys_bp <= 70:
            points += 3
        elif 71 <= sys_bp <= 80:
            points += 2
        elif 81 <= sys_bp <= 100:
            points += 1
        elif 101 <= sys_bp <= 199:
            points += 0
        elif sys_bp >= 200:
            points += 2
    
    if hr is not None:
        if hr <= 40:
            points += 2
        elif 41 <= hr <= 50:
            points += 1
        elif 51 <= hr <= 100:
            points += 0
        elif 101 <= hr <= 110:
            points += 1
        elif 111 <= hr <= 129:
            points += 2
        elif hr >= 130:
            points += 3
            
    if rr is not None:
        if rr < 9:
            points += 2
        elif 9 <= rr <= 14:  
            points += 0
        elif 15 <= rr <= 20:
            points += 1
        elif 21 <= rr <= 29:
            points += 2
        elif rr >= 30:
            points += 3

    if temp is not None:
        if temp < 35.0:
            points += 2
        elif 35.0 <= temp <= 38.4:
            points += 0
        elif temp >= 38.5:
            points += 2
            
    if GCS is not None: # score of consciousness
        if GCS <= 6:
            points += 3 # unresponsive. Can't be lower than 3
        elif 7 <= GCS <= 9:
            points += 2 # pain
        elif 10 <= GCS <= 13:
            points += 1 # verbal
        elif 14 <= GCS:
            points += 0 # alert. Can't be higher than 15
            
    return points

def calculateIMEWS(sys_bp=None, sbp_mean=None, hr=None, hr_mean=None, rr=None, rr_mean=None, temp=None, temp_mean=None, GCS=None):
    points = 0
    if sys_bp is not None:
        scale_bp = 1.49 # 13.75
        benchmark_bp = 150
        deviation_bp = sbp_mean - sys_bp
        if deviation_bp <= (70 - benchmark_bp) / scale_bp:
            points += 3
        elif (71 - benchmark_bp) / scale_bp <= deviation_bp <= (80 - benchmark_bp) / scale_bp:
            points += 2
        elif (81 - benchmark_bp) / scale_bp <= deviation_bp <= (100 - benchmark_bp) / scale_bp:
            points += 1
        elif (101 - benchmark_bp) / scale_bp <= deviation_bp <= (199 - benchmark_bp) / scale_bp:
            points += 0
        elif deviation_bp >= (200 - benchmark_bp) / scale_bp:
            points += 2

    if hr is not None:
        scale_hr = 1.4
        benchmark_hr = 75
        deviation_hr = hr_mean - hr
        if deviation_hr <= (40 - benchmark_hr) / scale_hr:
            points += 2
        elif (41 - benchmark_hr) / scale_hr <= deviation_hr <= (50 - benchmark_hr) / scale_hr:
            points += 1
        elif (51 - benchmark_hr) / scale_hr <= deviation_hr <= (100 - benchmark_hr) / scale_hr:
            points += 0
        elif (101 - benchmark_hr) / scale_hr <= deviation_hr <= (110 - benchmark_hr) / scale_hr:
            points += 1
        elif (111 - benchmark_hr) / scale_hr <= deviation_hr <= (129 - benchmark_hr) / scale_hr:
            points += 2
        elif deviation_hr >= (130 - benchmark_hr) / scale_hr:
            points += 3
            
    if rr is not None:
        scale_rr = 1.38
        benchmark_rr = 11.5
        deviation_rr = rr_mean - rr
        if deviation_rr  < (9 - benchmark_rr) / 1.38:
            points += 2
        elif (9 - benchmark_rr) / scale_rr <= deviation_rr <= (14 - benchmark_rr) / scale_rr:  
            points += 0
        elif (15 - benchmark_rr) / scale_rr <= deviation_rr <= (20 - benchmark_rr) / scale_rr:
            points += 1
        elif (21 - benchmark_rr) /scale_rr <= deviation_rr <= (29 - benchmark_rr) / scale_rr:
            points += 2
        elif deviation_rr >= (30 - benchmark_rr) / scale_rr:
            points += 3

    if temp is not None:
        scale_temp = 1.6
        benchmark_temp = 36.7
        deviation_temp = temp_mean - temp
        if deviation_temp < (35.0 - benchmark_temp) / scale_temp:
            points += 2
        elif (35.0 - benchmark_temp) /scale_temp <= deviation_temp <= (38.4 - benchmark_temp) / scale_temp:
            points += 0
        elif deviation_temp >= (38.5 - benchmark_temp) / scale_temp:
            points += 2
            
    if GCS is not None: # score of consciousness
        if GCS <= 6:
            points += 3 # unresponsive. Can't be lower than 3
        elif 7 <= GCS <= 9:
            points += 2 # pain
        elif 10 <= GCS <= 13:
            points += 1 # verbal
        elif 14 <= GCS:
            points += 0 # alert. Can't be higher than 15
            
    return points


def hr_upper_shift(age, slope, hr_cap):
    # −0.4 bpm per year after 40, capped
    shift = slope * max(0, age - 40)
    return max(shift, hr_cap)

def sbp_lower_shift(age, slope, sbp_cap):
    # +0.5 mmHg per year after 40, capped
    shift = slope * max(0, age - 40)
    return min(shift, sbp_cap)

def calculateAgeSpecificMEWS(sys_bp=None, hr=None, rr=None, temp=None, GCS=None, age=None):
    points = 0

    higher_shift = hr_upper_shift(age, -0.4, -30)
    lower_shift = sbp_lower_shift(age, 0.6, 10)

    # lower_shift = 0
    # if age <= 40:
    #     lower_shift = -10     
    # elif age <= 65:
    #     lower_shift = 0
    # elif age <= 80:
    #     lower_shift = +10
    # else:
    #     lower_shift = +10
    
    if sys_bp is not None:
        if sys_bp <= 70 + lower_shift:
            points += 3
        elif sys_bp <= 80 + lower_shift:
            points += 2
        elif sys_bp <= 100 + lower_shift:
            points += 1
        elif sys_bp <= 199:
            points += 0
        elif sys_bp >= 200:
            points += 2

    # higher_shift = 0
    # if age <= 40:
    #     higher_shift = 0
    # elif age <= 65:
    #     higher_shift = -10
    # elif age <= 80:
    #     higher_shift = -20
    # else:
    #     higher_shift = -30

    if hr is not None:
        if hr <= 40:
            points += 2
        elif hr <= 50:
            points += 1
        elif hr <= 100 + higher_shift:
            points += 0
        elif hr <= 110 + higher_shift:
            points += 1
        elif hr <= 129 + higher_shift:
            points += 2
        else: 
            points += 3

    if rr is not None:
        if rr < 9:
            points += 2
        elif 9 <= rr <= 14:  
            points += 0
        elif 15 <= rr <= 20:
            points += 1
        elif 21 <= rr <= 29:
            points += 2
        elif rr >= 30:
            points += 3

    if temp is not None:
        if temp < 35.0:
            points += 2
        elif 35.0 <= temp <= 38.4:
            points += 0
        elif temp >= 38.5:
            points += 2
            
    if GCS is not None: # score of consciousness
        if GCS <= 6:
            points += 3 # unresponsive. Can't be lower than 3
        elif 7 <= GCS <= 9:
            points += 2 # pain
        elif 10 <= GCS <= 13:
            points += 1 # verbal
        elif 14 <= GCS:
            points += 0 # alert. Can't be higher than 15
            
    return points
    
# def calculateIMEWS(sys_bp=None, sys_bp_diff_prev=None, hr=None, heart_rate_diff_prev=None, rr=None, respiratory_rate_diff_prev=None, temp=None, temperature_c_diff_prev=None, GCS=None):

#     points = 0
#     if sys_bp_diff_prev is not None:
#         abs_bp_diff = abs(sys_bp_diff_prev)
#         if abs_bp_diff >= 60:    
#             points += 3
#         elif abs_bp_diff >= 30:  
#             points += 2
#         elif abs_bp_diff >= 15:  
#             points += 1

#     if heart_rate_diff_prev is not None:
#         abs_hr_diff = abs(heart_rate_diff_prev)
#         if abs_hr_diff >= 40:
#             points += 3
#         elif abs_hr_diff >= 30:
#             points += 2
#         elif abs_hr_diff >= 15:
#             points += 1

#     if respiratory_rate_diff_prev is not None:
#         abs_rr_diff = abs(respiratory_rate_diff_prev)
#         if abs_rr_diff >= 10:
#             points += 3
#         elif abs_rr_diff >= 5:
#             points += 2

#     if temperature_c_diff_prev is not None:
#         abs_temp_diff = abs(temperature_c_diff_prev)
#         if abs_temp_diff >= 2:
#             points += 2
#         elif abs_temp_diff >= 1:
#             points += 1

#     if GCS is not None: # score of consciousness
#         if GCS <= 6:
#             points += 3 # unresponsive. Can't be lower than 3
#         elif 7 <= GCS <= 9:
#             points += 2 # pain
#         elif 10 <= GCS <= 13:
#             points += 1 # verbal
#         elif 14 <= GCS:
#             points += 0 # alert. Can't be higher than 15

#     # if GCS_diff is not None:
#     #     if GCS_diff <= -2:   
#     #         points += 3
#     #     elif GCS_diff <= -1: 
#     #         points += 2

#     return points


def evaluate(y_pred, y, plot_cm=False):
    accuracy = accuracy_score(y, y_pred)
    f1 = f1_score(y, y_pred)

    cm = confusion_matrix(y, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            
    if plot_cm:
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1])
        disp.plot(cmap=plt.cm.Blues)
        plt.title("Confusion Matrix")
        plt.show()
    
    return {
        'accuracy': accuracy,
        'f1': f1,
        'sensitivity': sensitivity,
        'specificity': specificity,
        'precision': precision
    }


def plotROC(y_true, y_scores):
    # fpr = False Positive Rate (1 - Specificity)
    # tpr = True Positive Rate (Sensitivity)
    plt.figure(figsize=(8, 6))
    auc_scores = []

    for y_score, name in y_scores:
        fpr, tpr, _ = roc_curve(y_true, y_score)
        roc_auc = auc(fpr, tpr) # area under curve
        plt.plot(
            fpr,
            tpr,
                lw=2,
                label=f'{name}(AUC = {roc_auc:.4f})'
            )
        auc_scores.append(roc_auc)

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (1 - Specificity)')
    plt.ylabel('True Positive Rate (Sensitivity)')
    plt.title('ROC Curve')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.show() 
        
    return auc_scores
    
    