import pandas as pd
import numpy as np

# C-MAPSS column names
COLUMNS = [
    'unit_id', 'cycle',
    'setting1', 'setting2', 'setting3',
    'sensor1', 'sensor2', 'sensor3', 'sensor4', 'sensor5',
    'sensor6', 'sensor7', 'sensor8', 'sensor9', 'sensor10',
    'sensor11', 'sensor12', 'sensor13', 'sensor14', 'sensor15',
    'sensor16', 'sensor17', 'sensor18', 'sensor19', 'sensor20', 'sensor21'
]

# Sensors with near-zero variance (drop these — they carry no signal)
DROP_SENSORS = ['sensor1', 'sensor5', 'sensor6', 'sensor10',
                'sensor16', 'sensor18', 'sensor19']

# The 17 useful sensors after dropping low-variance ones
USEFUL_SENSORS = [s for s in [f'sensor{i}' for i in range(1, 22)]
                  if s not in DROP_SENSORS]

FEATURE_COLS = ['setting1', 'setting2', 'setting3'] + USEFUL_SENSORS
# = 3 settings + 14 sensors = 17 features (matches what we'll send)


def load_dataset(filepath: str) -> pd.DataFrame:
    """Load C-MAPSS text file into DataFrame."""
    df = pd.read_csv(filepath, sep=r'\s+', header=None,
                     names=COLUMNS, index_col=False)
    return df


def compute_rul(df: pd.DataFrame) -> pd.DataFrame:
    """Add RUL column: max_cycle - current_cycle for each unit."""
    max_cycles = df.groupby('unit_id')['cycle'].max().reset_index()
    max_cycles.columns = ['unit_id', 'max_cycle']
    df = df.merge(max_cycles, on='unit_id')
    df['RUL'] = df['max_cycle'] - df['cycle']
    df.drop(columns=['max_cycle'], inplace=True)
    return df


def clip_rul(df: pd.DataFrame, max_rul: int = 130) -> pd.DataFrame:
    """
    Cap RUL at 130 cycles. Engines only degrade near end-of-life,
    so capping prevents the model from over-weighting early cycles.
    """
    df['RUL'] = df['RUL'].clip(upper=max_rul)
    return df


def add_rolling_features(df: pd.DataFrame,
                          windows: list = [5, 10]) -> pd.DataFrame:
    """
    Add rolling mean and std for each sensor — captures trend, not just snapshot.
    These are the most important features for temporal RUL prediction.
    """
    new_cols = {}
    for sensor in USEFUL_SENSORS:
        for w in windows:
            col_mean = f'{sensor}_roll_mean_{w}'
            col_std = f'{sensor}_roll_std_{w}'
            rolled = df.groupby('unit_id')[sensor].transform(
                lambda x: x.rolling(w, min_periods=1).mean()
            )
            rolled_std = df.groupby('unit_id')[sensor].transform(
                lambda x: x.rolling(w, min_periods=1).std().fillna(0)
            )
            new_cols[col_mean] = rolled
            new_cols[col_std] = rolled_std

    df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
    return df


def get_feature_columns(df: pd.DataFrame) -> list:
    """Return all feature column names (base + rolling)."""
    base = FEATURE_COLS
    rolling = [c for c in df.columns if '_roll_' in c]
    return base + rolling


def normalize_features(df: pd.DataFrame,
                        feature_cols: list,
                        scaler=None):
    """Min-max normalize. If scaler=None, fit a new one."""
    from sklearn.preprocessing import MinMaxScaler
    if scaler is None:
        scaler = MinMaxScaler()
        df[feature_cols] = scaler.fit_transform(df[feature_cols])
    else:
        df[feature_cols] = scaler.transform(df[feature_cols])
    return df, scaler


def label_failure_risk(rul: float) -> str:
    """Map RUL to risk label — mirrors Java RiskLevel enum."""
    if rul < 24:
        return 'CRITICAL'
    elif rul < 72:
        return 'HIGH'
    elif rul < 168:
        return 'MEDIUM'
    else:
        return 'LOW'