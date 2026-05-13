import wfdb
from wfdb import processing
import pandas as pd
from pprint import pprint
import numpy as np
import neurokit2 as nk # used for feature extraction from waveform
import wfdb.processing as wp
from scipy import signal  # This fixes the 'signal is not defined' error

# def cleanSignal(ecg_signal, nan_threshold):
        
#     if np.nanstd(ecg_signal) < 0.01: 
#             return None
    
#     nan_ratio = np.isnan(ecg_signal).mean()
#     if nan_ratio > nan_threshold:
#         return None
    
#     clean_signal = np.nan_to_num(ecg_signal, nan=0.0)    
#     return clean_signal

# def cleanSegment(data, fs):
#     # Use buttersworth filter, 5th order
#     sos = signal.butter(5, 0.5, btype='highpass', fs=fs, output='sos') # buttersworth filter
#     high_passed = signal.sosfiltfilt(sos, data)

#     # Powerline Filter
#     f0 = 60.0 
#     Q = 30.0  # Quality factor
#     b_notch, a_notch = signal.iirnotch(f0, Q, fs)
#     cleaned_signal = signal.filtfilt(b_notch, a_notch, high_passed)
#     return cleaned_signal

# def checkQualityECG(signal, r_peaks, fs):  
#     # Compute quality index (from 0 to 1)
#     quality_index = nk.ecg_quality(signal, rpeaks=r_peaks, sampling_rate=fs, method="averageQRS")

#     beat_qualities = quality_index[r_peaks]
#     high_quality_beats = beat_qualities >= 0.7 # if a beat is high quality enough
    
#     proportion_high_quality = np.sum(high_quality_beats) / len(beat_qualities)

#     is_valid_segment = proportion_high_quality > 0.50
    
#     return is_valid_segment

# def checkQualityPPG(signal, ppg_peaks, fs):  
#     quality_index = nk.ppg_quality(signal, sampling_rate=fs) # use ppg quality

#     beat_qualities = quality_index[ppg_peaks]
    
#     high_quality_beats = beat_qualities >= 0.7 
    
#     proportion_high_quality = np.sum(high_quality_beats) / len(beat_qualities)

#     is_valid_segment = proportion_high_quality > 0.50
        
#     return is_valid_segment

def removeOutliers(r_peaks, fs):
    rri = np.diff(r_peaks) / fs * 1000 # in ms
    if len(rri) == 0:
        return np.array([])

    rri = rri[(rri >= 300) & (rri <= 2000)] # heart rate between 30 and 200d

    mu = np.mean(rri)
    sigma = np.std(rri)

    if (mu < 300): # HR too low, or flatline
        return None
    if sigma == 0: # All beats are identical or list is empty
        return None 

    z_scores = np.abs(rri - mu) / sigma

    valid_mask = z_scores <= 3

    filtered_rri = rri[valid_mask]
    if (len(filtered_rri)) < 150: # not enough 
        return None
        
    return filtered_rri
    
def constructFeaturesNeurokit(r_peaks, fs, sqi, suffix=''):
    if suffix and not suffix.startswith('_'):
        suffix = f'_{suffix}'

    rri_ms = (np.diff(r_peaks) / fs) * 1000        

    heart_rate_signal = nk.ecg_rate(r_peaks, sampling_rate=fs, desired_length=None)
    hr_dict = {
        f'HR_Mean{suffix}': np.mean(heart_rate_signal),
        f'HR_Std{suffix}': np.std(heart_rate_signal),
        f'HR_Max{suffix}': np.max(heart_rate_signal),
        f'HR_Min{suffix}': np.min(heart_rate_signal),
        f'Quality{suffix}': sqi
    }

    
    hrv_df = nk.hrv(r_peaks, sampling_rate=fs)
    hrv_dict = hrv_df.to_dict(orient='records')[0]
    suffixed_hrv = {f"{k}{suffix}": v for k, v in hrv_dict.items()}

    return {**hr_dict, **suffixed_hrv}

# def constructFeaturesWFDB(peaks, fs, sqi, suffix=''):
#     rri = np.diff(peaks) * (1000 / fs)
    
#     # Z-score outlier removal
#     mean_rri = np.mean(rri)
#     std_rri = np.std(rri)

#     # Calculate Mean HR: 60,000 / average RR in ms
#     hr = 60000 / np.mean(rri)
    
#     # Calculate RMSSD: Root Mean Square of Successive Differences
#     diff_rri = np.abs(np.diff(rri))
#     rmssd = np.sqrt(np.mean(np.square(diff_rri)))
#     pNN50 = (np.sum(diff_rri > 50) / len(diff_rri)) * 100
    
#     return {
#         f'HR_Mean{suffix}': hr,
#         f'RMSSD{suffix}': rmssd,
#         f'RR_Mean{suffix}': np.mean(rri),
#         f'pNN50{suffix}': pNN50,
#         f'RR_Std{suffix}': np.std(rri)
#         f'Quality{suffix}': sqi
#     }

def addFlag(df, events, min_hours_to_event, max_hours_to_event): # given features and patients with cardiac arrest dates, combine and add flag.
    df = df.copy()
    # set all fields to datetime
    events['STARTTIME'] = pd.to_datetime(events['STARTTIME'])
    df['window_start_time'] = pd.to_datetime(df['window_start_time'], format='mixed')
    df['window_end_time'] = df['window_start_time'] + pd.Timedelta(minutes=5)

    df['window_id'] = range(len(df)) # to group back later
    
    merged_df = df.merge(
        events[['SUBJECT_ID', 'STARTTIME']], 
        on='SUBJECT_ID', 
        how='left'
    )

    merged_df['time_to_event'] = merged_df['STARTTIME'] - merged_df['window_end_time']

    # to simply add next
    min_td = pd.Timedelta(hours=min_hours_to_event)
    max_td = pd.Timedelta(hours=max_hours_to_event)

    merged_df['is_flagged'] = (
        (merged_df['time_to_event'] >= min_td) & 
        (merged_df['time_to_event'] <= max_td)
    )

    flag_series = merged_df.groupby('window_id')['is_flagged'].any() # check if flagged with any event of that person

    df['event_flag'] = df['window_id'].map(flag_series).fillna(False) 

    df = df.drop(columns=['window_id']) # remove id again

    return df

# def get_r_peaks(clean_signal, fs, method='neurokit'):
#     return nk.ecg_peaks(clean_signal, sampling_rate=fs, method='pantompkins1985')[1]["ECG_R_Peaks"]
    # else:
    #     # Check polarity! Is it more positive or negative?
    #     if np.abs(np.percentile(clean_signal, 5)) > np.abs(np.percentile(clean_signal, 95)):
    #         clean_signal = clean_signal * -1  # Flip it if it's inverted

    #     peaks = wp.xqrs_detect(sig=clean_signal, fs=fs, verbose=False)
    #     peaks = wp.correct_peaks(
    #         clean_signal, 
    #         peaks, 
    #         int(fs * 0.05),      
    #         int(fs * 0.1),      
    #         peak_dir='up'
    #     )         
    #     return peaks


def process_single_record(task_dict, window_size_sec):
    record_features = []
    excluded_windows = 0
    total_windows = 0
    try:
        name = task_dict['seg_name']
        path_dir = task_dict['dir']
        start_time = pd.to_datetime(task_dict['start_time'])
        
        path = f"{path_dir}/{name}"
        header = wfdb.rdheader(path)
        fs = round(header.fs)

        full_record = wfdb.rdrecord(path) 
        sig_names = full_record.sig_name

        samples_per_window = int(window_size_sec * fs)
        num_windows = len(full_record.p_signal) // samples_per_window        
        
        for win_idx in range(num_windows):
            start = int(win_idx * samples_per_window)
            end = int(start + samples_per_window)
            
            data_ii, data_v, data_ppg = {}, {}, {}

            # --- Lead II ---
            idx_ii = sig_names.index('II')

            raw_ii = nk.ecg_clean(full_record.p_signal[start:end, idx_ii], sampling_rate=fs, method='biosppy')
            peaks_ii = nk.ecg_peaks(raw_ii, sampling_rate=fs, method='pantompkins1985')[1]["ECG_R_Peaks"]

            sqi_ii = nk.ecg_quality(raw_ii, sampling_rate=fs, method='average')

            indices_ii, rri_ii, _ = nk.intervals_process(peaks_ii, 
                                       sampling_rate=fs, 
                                       interpolation_rate=100, 
                                       remove_outliers=True, 
                                       method='physionet')

            
            data_ii = constructFeaturesNeurokit(indices_ii, fs, sqi_ii, suffix='_LeadII')

            # --- Lead V ---
            idx_v = sig_names.index('V')
            
            raw_v = nk.ecg_clean(full_record.p_signal[start:end, idx_v], sampling_rate=fs, method='biosppy')
            peaks_v= nk.ecg_peaks(raw_v, sampling_rate=fs, method='pantompkins1985')[1]["ECG_R_Peaks"]

            sqi_v = nk.ecg_quality(raw_v, sampling_rate=fs, method='average')

            indices_v, rri_v, _ = nk.intervals_process(peaks_v, 
                                       sampling_rate=fs, 
                                       interpolation_rate=100, 
                                       remove_outliers=True, 
                                       method='physionet')
            
            data_v = constructFeaturesNeurokit(indices_v, fs, sqi_v, suffix='_LeadV')
            
            # --- PPG ---
            idx_ppg = sig_names.index('PLETH')

            sig_ppg = nk.ppg_clean(full_record.p_signal[start:end, idx_ppg], sampling_rate=fs, method='elgendi')
            ppg_peaks = nk.ppg_findpeaks(sig_ppg, sampling_rate=fs)["PPG_Peaks"]

            ppg_quality_scores = nk.ppg_quality(sig_ppg, peaks=ppg_peaks, sampling_rate=fs, method='elgendi')
            sqi_ppg = np.mean(ppg_quality_scores) if len(ppg_quality_scores) > 0 else 0.0
            
            indices_ppg, rri_ppg, _ = nk.intervals_process(ppg_peaks, 
                                                  sampling_rate=fs, 
                                                  interpolation_rate=100, 
                                                  remove_outliers=True, 
                                                  method='physionet')
            data_ppg = constructFeaturesNeurokit(indices_ppg, fs, sqi_ppg, suffix='_PPG')

            row = {**data_ii, **data_v, **data_ppg}
                
            window_start = start_time + pd.Timedelta(seconds=(start/fs))
            row.update({
                'segment_name': name,
                'window_start_time': window_start,
                'SUBJECT_ID': int(path_dir.split('/')[5].replace('p', ''))
            })
            record_features.append(row)
            # print(f"Window {win_idx}: Success (All signals valid)")
            # else:
            #     print(f"Window {win_idx}: Rejected (Missing: "
            #           f"{'II ' if not data_ii else ''}"
            #           f"{'V ' if not data_v else ''}"
            #           f"{'PPG' if not data_ppg else ''})")
                    
        return record_features

    except Exception as e:
        import traceback
        traceback.print_exc()
        return record_features