import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder

# Meant for MIMICIV, requires columns heart_rate, respiratory_rate, o2_saturation, temperature_c and sys_bp and dias_bp.
def removeOutliers(df):
    df_clean = df.copy()

    is_outlier = pd.Series(False, index=df_clean.index)

    is_outlier |= (df_clean['vital_name'] == 'heart_rate') & \
                           ((df_clean['valuenum'] < 0) | (df_clean['valuenum'] > 225))

    is_outlier |= (df_clean['vital_name'] == 'respiratory_rate') & \
                           ((df_clean['valuenum'] < 0) | (df_clean['valuenum'] > 40))

    is_outlier |= (df_clean['vital_name'] == 'o2_saturation') & \
                           ((df_clean['valuenum'] < 0) | (df_clean['valuenum'] > 120))

    is_outlier |= (df_clean['vital_name'] == 'temperature_c') & \
                           ((df_clean['valuenum'] < 30) | (df_clean['valuenum'] > 45))

    is_outlier |= (df_clean['vital_name'] == 'sys_bp') & \
                           ((df_clean['valuenum'] < 40) | (df_clean['valuenum'] > 250))

    is_outlier |= (df_clean['vital_name'] == 'dias_bp') & \
                           ((df_clean['valuenum'] < 20) | (df_clean['valuenum'] > 140))

    df_clean = df_clean[~is_outlier].copy()

    return df_clean

def getWindows(window_size, df): # window_size in hours
    if df.empty:
        return df
    # take the first charttime as start of window for each stay
    df = df.sort_values(['subject_id', 'stay_id', 'charttime']).copy()
    # compute window_id per stay
    df['window_id'] = ((df['charttime'] - df.groupby(['subject_id', 'stay_id'])['charttime'].transform('min'))
                       .dt.total_seconds() // (window_size * 3600)).astype(int)
    return df

def getSlidingWindows(window_size, step_size, df):
    df = df.sort_values(['subject_id', 'stay_id', 'charttime']).copy()

    window_delta = pd.Timedelta(hours=window_size)
    step_delta = pd.Timedelta(hours=step_size)

    global_id = 0

    all_windows = []

    for (subj, stay), stay_df in df.groupby(['subject_id', 'stay_id'], sort=False):
        times = stay_df['charttime'].values   # numpy datetime64 array
        t_min = times.min()
        t_max = times.max()
        start = t_min

        while start <= t_max:
            end = start + window_delta
            window_df = stay_df[(stay_df['charttime'] >= start) & (stay_df['charttime'] < end)]
            if not window_df.empty:
                window_df = window_df.copy()
                window_df['window_start'] = start
                window_df['window_end'] = end

                window_df['window_id'] = global_id
                
                global_id += 1
                all_windows.append(window_df)
            start += step_delta

    return pd.concat(all_windows)

def addFlag(df, hours_till_event):
    # compute time difference in hours
    df['hours_until_ca'] = (
        df['cardiac_arrest_time'] - df['charttime']
    ).dt.total_seconds() / 3600

    df['cardiac_arrest_flag'] = (df['hours_until_ca'] >= 0.5) & (df['hours_until_ca'] <= hours_till_event)    

    # if no cardiac arrest
    df.loc[df['cardiac_arrest_time'].isna(), 'cardiac_arrest_flag'] = False

    return df

# def addTimeFeature(df, bin_size): # if bin_size = 3: [0,3], [3, 6] up till 24.
#     hours = df_flagged['charttime'].dt.hour
#     bin = (hours // bin_size).astype(int)
    
#     df['time_of_day'] = bin.apply(
#         lambda b: f"{b*step_size:02d}:00–{(b+1)*step_size:02d}:00"
#     )
    
#     return df

def aggregateWindowsBaseline(df):
    df = df.sort_values(by=['subject_id', 'stay_id', 'window_id', 'charttime'])

    df_mews = df.pivot_table(
        index=['subject_id', 'stay_id', 'window_id'], 
        columns='vital_name',
        values='valuenum',
        aggfunc='last' # takes last measure. Not highest.
    ).reset_index()
    
    df_meta = df[['subject_id', 'stay_id', 'window_id', 'gender', 'age', 'race']].drop_duplicates()
    
    # add flag if CA flag is present in every reading in window.
    flag_df = df.groupby(['subject_id', 'stay_id', 'window_id']).agg(
        cardiac_arrest_flag=('cardiac_arrest_flag', 'min') 
    ).reset_index()
    
    df_wide = df_meta.merge(df_mews, on=['subject_id', 'stay_id', 'window_id'], how='left')
    df_wide = df_wide.merge(flag_df, on=['subject_id', 'stay_id', 'window_id'], how='left')
    
    return df_wide

def aggregateWindowsXGB(df):
    # aggregate health values
    df_meta = df[['subject_id', 'stay_id', 'window_id', 'gender', 'anchor_age', 'race']].drop_duplicates()

    # add flag if CA flag is present in every reading in window.
    flag_df = df.groupby(['subject_id', 'stay_id', 'window_id']).agg(
        cardiac_arrest_flag=('cardiac_arrest_flag', 'min') 
    ).reset_index()

    # aggregate vitals to mean,max,min,std
    agg_df = df.groupby(['subject_id', 'stay_id', 'window_id', 'vital_name']).agg(
        avg_val=('valuenum', 'mean'),
        max_val=('valuenum', 'max'),
        min_val=('valuenum', 'min'),
        std_val=('valuenum', 'std')
    ).reset_index()    
    
    avg_df = agg_df.pivot_table(
        index=['subject_id', 'stay_id', 'window_id'],
        columns='vital_name',
        values='avg_val'
    ).add_prefix('avg_').reset_index()

    max_df = agg_df.pivot_table(
        index=['subject_id', 'stay_id', 'window_id'],
        columns='vital_name',
        values='max_val'
    ).add_prefix('max_').reset_index()

    min_df = agg_df.pivot_table(
        index=['subject_id', 'stay_id', 'window_id'],
        columns='vital_name',
        values='min_val'
    ).add_prefix('min_').reset_index()

    std_df = agg_df.pivot_table(
        index=['subject_id', 'stay_id', 'window_id'],
        columns='vital_name',
        values='std_val'
    ).add_prefix('std_').reset_index() 

    # quartiles

    df['time_quartile'] = np.ceil(
        df.groupby(['subject_id', 'stay_id', 'window_id'])['charttime'].rank(pct=True) * 4
    ).astype(int)  
    
    q_agg = df.groupby(['subject_id', 'stay_id', 'window_id', 'vital_name', 'time_quartile'])['valuenum'].mean().reset_index()

    q_pivot = q_agg.pivot_table(
        index=['subject_id', 'stay_id', 'window_id'],
        columns=['vital_name', 'time_quartile'],
        values='valuenum'
    )
    q_pivot.columns = [f'mean_q{int(q)}_{vital}' for vital, q in q_pivot.columns]
    q_pivot = q_pivot.reset_index()

    # Compute quartiles

    df_wide = df_meta.merge(avg_df, on=['subject_id', 'stay_id', 'window_id'], how='left')
    df_wide = df_wide.merge(max_df, on=['subject_id', 'stay_id', 'window_id'], how='left')
    df_wide = df_wide.merge(min_df, on=['subject_id', 'stay_id', 'window_id'], how='left')
    df_wide = df_wide.merge(std_df, on=['subject_id', 'stay_id', 'window_id'], how='left')
    df_wide = df_wide.merge(q_pivot, on=['subject_id', 'stay_id', 'window_id'], how='left')
    df_wide = df_wide.merge(flag_df, on=['subject_id', 'stay_id', 'window_id'], how='left')

    return df_wide

def standardizeTemperature(df):
    mask_fahrenheit =  df['vital_name'] == 'temperature_f' # find temperature_f values

    df.loc[mask_fahrenheit, 'valuenum'] = (
        (df.loc[mask_fahrenheit, 'valuenum'] - 32) * (5/9) # change value to c
    )
    df.loc[mask_fahrenheit, 'vital_name'] = 'temperature_c' # also change name to temp_c
    
    return df

def standardizeBP(df):
    mask_fahrenheit =  df['vital_name'] == 'temperature_f' # find temperature_f values

    df.loc[mask_fahrenheit, 'valuenum'] = (
        (df.loc[mask_fahrenheit, 'valuenum'] - 32) * (5/9) # change value to c
    )
    df.loc[mask_fahrenheit, 'vital_name'] = 'temperature_c' # also change name to temp_c
    
    return df

def fillMissingValues(df, cols_to_exclude):
    df = df.sort_values(['subject_id', 'stay_id', 'window_id'])

    all_cols = df.columns
    cols_to_fill = list(set(all_cols) - set(cols_to_exclude))

    # Only fill those columns, leave others untouched
    df[cols_to_fill] = (
        df.groupby(['subject_id', 'stay_id'])[cols_to_fill].ffill()
    )

    df[cols_to_fill] = (
        df.groupby(['subject_id', 'stay_id'])[cols_to_fill].bfill()
    )

    return df


def encode(df_train, df_test):
    # one hot encode
    drop_cols = ['cardiac_arrest_flag', 'subject_id', 'stay_id', 'window_id']
    cat_cols=['gender', 'race']
    numeric_cols = [c for c in df_train.columns if c not in drop_cols + cat_cols]
    
    X_train_num = df_train[numeric_cols]
    X_test_num = df_test[numeric_cols]
    
    y_train = df_train['cardiac_arrest_flag'].astype(int).values
    y_test = df_test['cardiac_arrest_flag'].astype(int).values

    encoder = OneHotEncoder(drop=None, handle_unknown='ignore') # handle unknown?
    X_train_cat = encoder.fit_transform(df_train[cat_cols])  # Fit on train
    X_test_cat = encoder.transform(df_test[cat_cols])        # Transform test

    X_train_cat = pd.DataFrame(X_train_cat.toarray(), columns=encoder.get_feature_names_out(cat_cols), index=df_train.index)
    X_test_cat = pd.DataFrame(X_test_cat.toarray(), columns=encoder.get_feature_names_out(cat_cols), index=df_test.index)

    # combine again
    X_train_final = pd.concat([X_train_num, X_train_cat], axis=1)
    X_test_final = pd.concat([X_test_num, X_test_cat], axis=1)

    return X_train_final, y_train, X_test_final, y_test







