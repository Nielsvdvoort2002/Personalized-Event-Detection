import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import OneHotEncoder
from pathlib import Path
import wfdb
from datetime import datetime, timedelta


local_dir = 'data/physionet.org/files/mimic3wdb-matched/1.0'
online_dir = 'mimic3wdb/1.0/matched'

# Loads MIMIC-IV Data from the query in the data.csv file.
def setupMIMICIV():
    df = pd.read_csv("data/data_iv.csv", sep="\t")

    item_map = {
        220045: 'heart_rate',
        220210: 'respiratory_rate',
        220277: 'o2_saturation',
        220179: 'sys_bp', # Non Invasive Blood Pressure systolic
        220180: 'dias_bp', # Non Invasive Blood Pressure diastolic
        220181: 'mean_bp', # Non Invasive Blood Pressure mean
        220050: 'sys_bp', # arterial blood pressure systolic
        220051: 'dias_bp', # arterial blood pressure diastolic
        220052: 'mean_bp', # arterial blood pressure mean GIVING SAME NAME AUTOMATICALLY COMBINES
        223761: 'temperature_f',
        223762: 'temperature_c',
        223900: 'GCS - Verbal Response',
        220739: 'GCS - Eye Opening',
        223901: 'GCS - Motor Response'
        # 224639: 'Daily Weight' # Daily Weight. Dropped for now.
    }
    
    df['vital_name'] = df['itemid'].map(item_map)
    df['charttime'] = pd.to_datetime(df['charttime'])
    df['cardiac_arrest_time'] = pd.to_datetime(df['cardiac_arrest_time'])


    df['admittime'] = pd.to_datetime(df['admittime'])

    birth_year = df['anchor_year'] - df['anchor_age']

    df['age'] = df['admittime'].dt.year - birth_year
    
    columns_to_remove = ['intime', 'outtime', 'value', 'anchor_age', 'anchor_year', 'anchor_year_group']

    # Create a new DataFrame without the columns in the list
    df = df.drop(columns=columns_to_remove)

    return df

# Loads chartevents from MIMIC-III in chunks, looks for cardiac arrest rhythms.
def loadChartEvents(interesting_items):
    # Path to the compressed csv
    file_path = 'data/physionet.org/files/mimiciii/1.4/CHARTEVENTS.csv'

    keep_cols = ['SUBJECT_ID', 'ITEMID', 'CHARTTIME', 'VALUE', 'VALUENUM']

        
    chunks = pd.read_csv(file_path, chunksize=100000, usecols=keep_cols)
    
    processed_data = []
    for chunk in chunks:
        # Filter immediately to keep the data small
        filtered_chunk = chunk[chunk['ITEMID'].isin(interesting_items)]
        processed_data.append(filtered_chunk)
    
    # Combine only the filtered rows
    final_df = pd.concat(processed_data)
    
    return final_df

# Returns a list of records from the local MIMIC-III Waveform database.
def loadRecords(unique_patients, islocal):
    if islocal:
        subjects = [d for d in os.listdir(local_dir) if os.path.isdir(os.path.join(local_dir, d))]
        print(f"The '{local_dir}' database contains data from {len(subjects)} subjects")
        
        records = []
        for root, dirs, files in os.walk(local_dir):
                for file in files:
                    if file.endswith('.hea') and not file.endswith('n.hea') and '_layout' not in file:
                        
                        record_name = file.replace('.hea', '')
                        
                        full_path = Path(root) / record_name
                        records.append(full_path)
    
        print(f"Found {len(records)} records locally.")
        return records
    else:
        patient_set = {f"p{int(pid):06d}" for pid in unique_patients}
        
        all_paths = wfdb.get_record_list('mimic3wdb/1.0/matched')

        all_remote_records = []
        
        # Mirroring the local logic: iterate through the 'files' (paths)
        for path in all_paths:
            # A path looks like 'p00/p000079/3314767'
            parts = path.split('/')
            
            # Ensure the path is deep enough to contain a patient ID
            if len(parts) >= 2:
                prefix = parts[0]
                subject_id = parts[1]
                record_name = parts[2]
                
                # Check if this subject is in our target list
                if subject_id in patient_set:
                    
                    # Mirroring your filters: not numerics ('n') and no layouts
                    if not record_name.endswith('n') and '_layout' not in record_name:
                        
                        # We store a dict to make it easy for rdrecord/rdheader later
                        all_remote_records.append(
                            f"mimic3wdb/1.0/matched/{prefix}/{subject_id}"
                        )

        print(f"Found {len(all_remote_records)} remote records.")
        return all_remote_records
        

# Goes through all records and returns the ones which follow requirements
def findSuitableRecords(required_sigs, req_seg_duration, records, islocal):
    matching_recs = {'dir': [], 'seg_name': [], 'length': []}

    # Only the master record has date strings, so filter through those.
    master_records = [r for r in records if '-' in r.name]

    for record_path in master_records:
        print(f'Processing Master Record: {record_path.name}')
        try:
            master_header = wfdb.rdheader(str(record_path), rd_segments=True) # find header
            if not master_header.seg_name:
                continue
                
            for seg_name in master_header.seg_name:
                # '~' represents a gap in recording
                if seg_name == '~':
                    continue
                seg_path = record_path.parent / seg_name
                
                try:
                    seg_hdr = wfdb.rdheader(str(seg_path))
                    seg_len_sec = seg_hdr.sig_len / seg_hdr.fs
                    # Check if length is longer than requirement
                    if seg_len_sec < req_seg_duration:
                        continue
                        
                    # Check if all required signals are present
                    if all(sig in seg_hdr.sig_name for sig in required_sigs):
                        matching_recs['dir'].append(str(record_path.parent))
                        matching_recs['seg_name'].append(seg_name)
                        matching_recs['length'].append(seg_len_sec)
                        print(f'  - Found Match: {seg_name} ({seg_len_sec/60:.1f} mins)')

                except Exception:
                    # Some segments might be missing or corrupted locally
                    continue   
        except Exception as e:
            print(f'  - Error reading master {record_path.name}: {e}')
            continue

    df = pd.DataFrame(matching_recs)
    return df

# # Goes through all records and returns the ones which follow requirements
# def findSuitableRecordsOnline(required_sigs, req_seg_duration, patient_dirs):
#     matching_recs = {'dir': [], 'seg_name': [], 'length': [], 'base_datetime': []}

#     for patient_dir in patient_dirs:
#         print(f'Searching in patient folder: {patient_dir}')
#         try:
#             record_list = wfdb.get_record_list(patient_dir)
            
#             for rec_name in record_list:
#                 if '-' in rec_name and not rec_name.endswith('n'): 
                    
#                     print(f'  Processing Master Record: {rec_name}')
#                     master_hdr = wfdb.rdheader(rec_name, pn_dir=patient_dir, rd_segments=True)
                    
#                     if not master_hdr.seg_name:
#                         continue
                    
#                     for seg_name in master_hdr.seg_name:
#                         if seg_name == '~': # Skip gaps 
#                             continue
                        
#                         try:
#                             # Read segment header to check leads and length 
#                             seg_hdr = wfdb.rdheader(seg_name, pn_dir=patient_dir) 
#                             seg_len_sec = seg_hdr.sig_len / seg_hdr.fs 
                            
#                             # Check if segment meets your length and signal requirements 
#                             if seg_len_sec >= req_seg_duration: 
#                                 if all(sig in seg_hdr.sig_name for sig in required_sigs): 
#                                     matching_recs['dir'].append(patient_dir)
#                                     matching_recs['seg_name'].append(seg_name) 
#                                     matching_recs['length'].append(seg_len_sec)
#                                     matching_recs['base_datetime'].append(master_hdr.base_datetime) 
#                                     print(f'    - Match: {seg_name} ({seg_len_sec/3600:.1f} hrs)') 
#                         except:
#                             continue
#         except Exception as e:
#             print(f'  Error accessing {patient_dir}: {e}') 
#             continue

#     return pd.DataFrame(matching_recs) 

def findAllRecordsLongerThan(records, min_length_sec=300):
    all_records = []
    for full_path in records:
        parts = full_path.split('/')
        pn_dir = "/".join(parts[:-1])
        record_name = parts[-1]
        
        # Skip segment files if they were accidentally passed as master records
        if ('_' in record_name and '-' not in record_name) or 'layout' in record_name:
            continue
        print(parts)

        try:
            header = wfdb.rdheader(record_name, pn_dir=pn_dir, rd_segments=True)
            
            base_dt = datetime.combine(header.base_date, header.base_time)
            fs = header.fs
            elapsed = 0
    
            for name, length in zip(header.seg_name, header.seg_len):
                duration = length / fs
                
                # Logic: Must not be a null segment, must not be a layout, 
                # and must be long enough for our analysis.
                if name != '~' and 'layout' not in name:
                    if duration >= min_length_sec:
                        all_records.append({
                            'pn_dir': pn_dir,
                            'seg_name': name,
                            'fs': fs
                        })
                        print(f"Included file: {name} with length {length / fs}s")
                
                # Always track elapsed time to keep the timeline accurate
                elapsed += length
                
        except Exception as e:
            print(f"Skipping {record_name}: {e}")

    return pd.DataFrame(all_records)

# Compute length for all MIMIC-III Waveform lengths
def findAllRecords(records):

    all_records = []
    for full_path in records:
        parts = full_path.split('/')
        pn_dir = "/".join(parts[:-1])
        record_name = parts[-1]
        if ('_' in record_name and '-' not in record_name) or 'layout' in record_name:
            continue
        print(parts)

        try:
            header = wfdb.rdheader(record_name, pn_dir=pn_dir, rd_segments=True)
    
            base_dt = datetime.combine(header.base_date, header.base_time)
            fs = header.fs
            elapsed = 0
    
            for name, length in zip(header.seg_name, header.seg_len):
                if name != '~' and 'layout' not in name:
                    start_time = base_dt + timedelta(seconds=(elapsed / fs))
                    all_records.append({
                        'pn_dir': pn_dir,
                        'seg_name': name,
                        'length_sec': length / fs,
                        'start_time': start_time
                    })
                elapsed += length
        except Exception as e:
            print(f"Couldn't connect for {record_name}")

    return pd.DataFrame(all_records)

# Plot a part of a record
def plotSegment(rel_segment_no, matching_recs, start_seconds, n_seconds_to_load):
    segment_names = matching_recs['seg_name']
    segment_dirs = matching_recs['dir']

    rel_segment_name = segment_names[rel_segment_no]
    rel_segment_dir = segment_dirs[rel_segment_no]
    
    segment_metadata = wfdb.rdheader(rel_segment_dir + '/' + rel_segment_name)

    print(f"Metadata loaded from segment: {rel_segment_name}")
    fs = round(segment_metadata.fs) # find frequency 
    
    sampfrom = fs * start_seconds
    sampto = fs * (start_seconds + n_seconds_to_load)
    
    segment_data = wfdb.rdrecord(record_name=rel_segment_dir + '/' + rel_segment_name,
                                 sampfrom=sampfrom,
                                 sampto=sampto)
    
    wfdb.plot_wfdb(record=segment_data,
                time_units='seconds') 



