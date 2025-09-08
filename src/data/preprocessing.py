import pandas as pd
import typing as tp
import numpy as np

def preprocess_data(file_path: str) -> tp.Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """
    Reads a pickle file, performs preprocessing, and separates features and target.

    Args:
        file_path (str): Path to the .pkl file.

    Returns:
        tp.Tuple[pd.DataFrame, pd.DataFrame, pd.Series]: A tuple containing
        the timeseries features, tabular features, and the target series.
    """
    print(f"Loading and preprocessing data from {file_path}...")
    
    # 1. Load the dataframe from pickle file
    df = pd.read_pickle(file_path)

    # 2. <<< 여기에 사용자 정의 전처리 로직을 추가하세요 >>>
    # 예: 결측치 처리, 스케일링, 피처 엔지니어링 등
    # df['new_feature'] = df['feature1'] * df['feature2']
    
    # 3. Separate features (X) and target (y)
    # 아래는 예시이며, 실제 컬럼명에 맞게 수정해야 합니다.
    # target_column = 'target'
    # timeseries_columns = [col for col in df.columns if 'ts_' in col]
    # tabular_columns = [col for col in df.columns if 'tab_' in col]

    # X_ts = df[timeseries_columns]
    # X_tab = df[tabular_columns]
    # y = df[target_column]
    
    # --- 임시 더미 데이터 반환 (사용자 로직 추가 전까지) ---
    # 실제 구현 시 이 부분은 삭제하고 위의 로직을 완성해야 합니다.
    print("Warning: Using dummy data separation. Please implement actual logic in preprocessing.py")
    num_samples = len(df)
    X_ts = pd.DataFrame(np.random.randn(num_samples, 500), columns=[f'ts_{i}' for i in range(500)])
    X_tab = pd.DataFrame(np.random.randn(num_samples, 15), columns=[f'tab_{i}' for i in range(15)])
    y = pd.Series(np.random.randn(num_samples), name='target')
    # --- 임시 더미 데이터 끝 ---

    print("Preprocessing finished.")
    
    return X_ts, X_tab, y
