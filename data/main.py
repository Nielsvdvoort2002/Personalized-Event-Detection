import wfdb
import pandas as pd
import numpy as np
import neurokit2 as nk # used for feature extraction from waveform
import multiprocessing as mp  # Add this line
import os

LOGS_DIR = os.path.join(os.getcwd(), "logs_missing")
RESULTS_DIR = os.path.join(os.getcwd(), "results")
    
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

def process_single_record(task_dict, window_size_sec):
    record_features = []
    excluded_windows = 0
    total_windows = 0
    try:
        name = task_dict['seg_name']
        pn_dir = task_dict['pn_dir']
        start_time = pd.to_datetime(task_dict['start_time'])

        safe_name = name.replace('/', '_')
        out_file = os.path.join(RESULTS_DIR, f"{safe_name}.parquet")
        
        header = wfdb.rdheader(name, pn_dir=pn_dir)
        fs = round(header.fs)

        full_record = wfdb.rdrecord(name, pn_dir=pn_dir) 
        sig_names = full_record.sig_name

        samples_per_window = int(window_size_sec * fs)
        num_windows = len(full_record.p_signal) // samples_per_window        
        
        for win_idx in range(num_windows):
            start = int(win_idx * samples_per_window)
            end = int(start + samples_per_window)
            
            data_ii, data_v, data_ppg = {}, {}, {}

            # Lead II
            if 'II' in sig_names:
                idx_ii = sig_names.index('II')
    
                raw_ii = nk.ecg_clean(full_record.p_signal[start:end, idx_ii], sampling_rate=fs, method='biosppy')
                peaks_ii = nk.ecg_peaks(raw_ii, sampling_rate=fs, method='pantompkins1985')[1]["ECG_R_Peaks"]
                if 150 < len(peaks_ii) < 1100:
                    try:
                        sqi_ii_vals = nk.ecg_quality(raw_ii, sampling_rate=fs, method='averageQRS')
                        sqi_ii = float(np.nanmean(sqi_ii_vals))
                    except Exception:
                        sqi_ii = 0.0
                    try:   
                        indices_ii, rri_ii, _ = nk.intervals_process(peaks_ii, 
                                               sampling_rate=fs, 
                                               interpolation_rate=100, 
                                               remove_outliers=True, 
                                               method='physionet')
        
                    
                        data_ii = constructFeaturesNeurokit(indices_ii, fs, sqi_ii, suffix='_LeadII')
                    except Exception:
                        print('Error processing Lead II')
                        data_ii = {}
            # Lead V 
            if 'V' in sig_names:
                idx_v = sig_names.index('V')
                
                raw_v = nk.ecg_clean(full_record.p_signal[start:end, idx_v], sampling_rate=fs, method='biosppy')
                peaks_v= nk.ecg_peaks(raw_v, sampling_rate=fs, method='pantompkins1985')[1]["ECG_R_Peaks"]
                if 150 < len(peaks_v) < 1100:
                    try:
                        sqi_v_vals = nk.ecg_quality(raw_v, sampling_rate=fs, method='averageQRS')
                        sqi_v = float(np.nanmean(sqi_v_vals))                    
                    except Exception:
                        sqi_v = 0.0

                    try:
                        indices_v, rri_v, _ = nk.intervals_process(peaks_v, 
                                               sampling_rate=fs, 
                                               interpolation_rate=100, 
                                               remove_outliers=True, 
                                               method='physionet')
                    
                        data_v = constructFeaturesNeurokit(indices_v, fs, sqi_v, suffix='_LeadV')
                    except Exception:
                        print('Error processing Lead V')
                        data_v = {}

            # PPG
            if 'PLETH' in sig_names:
                idx_ppg = sig_names.index('PLETH')
    
                sig_ppg = nk.ppg_clean(full_record.p_signal[start:end, idx_ppg], sampling_rate=fs, method='elgendi')
                ppg_peaks = nk.ppg_findpeaks(sig_ppg, sampling_rate=fs)["PPG_Peaks"]
                if 150 < len(ppg_peaks) < 1100:
                    try: 
                        ppg_quality_scores = nk.ppg_quality(sig_ppg, peaks=ppg_peaks, sampling_rate=fs, method='templatematch')
                        sqi_ppg = float(np.nanmean(ppg_quality_scores))                    
                    except Exception:
                        sqi_ppg = 0.0
                    try:
                        indices_ppg, rri_ppg, _ = nk.intervals_process(ppg_peaks, 
                                                          sampling_rate=fs, 
                                                          interpolation_rate=100, 
                                                          remove_outliers=True, 
                                                          method='physionet')
                        data_ppg = constructFeaturesNeurokit(indices_ppg, fs, sqi_ppg, suffix='_PPG')
                    except Exception:
                        print('Error processing PPG')
                        data_ppg = {}

            # Combine
            if data_ii or data_v or data_ppg:
                row = {**data_ii, **data_v, **data_ppg}
                    
                window_start = start_time + pd.Timedelta(seconds=(start/fs))
                row.update({
                    'segment_name': name,
                    'window_start_time': window_start,
                    'SUBJECT_ID': int(pn_dir.split('/')[4].replace('p', ''))
                })
                record_features.append(row)

        if record_features:
            pd.DataFrame(record_features).to_parquet(out_file, engine='fastparquet')
        else:
            pd.DataFrame([{
                'seg_name': name
            }]).to_csv(os.path.join(LOGS_DIR, f"{safe_name}.csv"))
        return record_features

    except Exception as e:
        import traceback
        traceback.print_exc()
        return record_features

def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)
    
    matching_recs = pd.read_csv('recs_04_01.csv')
    
    task_id = int(os.environ.get('SLURM_ARRAY_TASK_ID', 0))
    
    chunk_size = 20
    start_index = task_id * chunk_size
    end_index = start_index + chunk_size

    batch = matching_recs.iloc[start_index:end_index]

    args = [(row, 5*60) for _, row in batch.iterrows()]

    # Use a Pool of 2 processes
    with mp.Pool(processes=2) as pool:
        pool.starmap(process_single_record, args)

    print(f'Finished processing task {task_id}')


if __name__=="__main__":
    main()