import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def load_and_clean_data(filepath, asset_name):
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"Error: The file '{filepath}' was not found. Please ensure it is in the same directory as the script.")
        return None

    #clean column names by stripping whitespace and making them a consistent case (Title Case)
    df.columns = df.columns.str.strip().str.title()

    # Standardize 'Vol.' to 'Volume' if it exists
    df.rename(columns={'Vol.': 'Volume'}, inplace=True)

    # Handle the ambiguity between 'Date' and 'Price' based on the file's structure.
    if 'Date' in df.columns:
        if 'Price' in df.columns:
            df.rename(columns={'Price': 'Close'}, inplace=True)

    # Changing Price to Date for more clarification
    elif 'Price' in df.columns:
        df.rename(columns={'Price': 'Date'}, inplace=True)

    required_cols = ['Date', 'Close', 'Volume']
    if not all(col in df.columns for col in required_cols):
        print(f"Error: One or more required columns (Date, Close, Volume) not found in {filepath}.")
        print(f"Columns found after attempting to standardize: {df.columns.tolist()}")
        return None

    # Convert 'Date' column to datetime objects.
    # Using errors='coerce' will turn any unparseable date formats into NaT (Not a Time).
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')

    df.dropna(subset=['Date'], inplace=True)

    # Clean numeric columns, converting formats like '1,000', '1M', '1B', '1K' to numbers.
    for col in ['Close', 'Volume']:
        if df[col].dtype == 'object':
            df[col] = df[col].astype(str).str.replace(',', '', regex=False)
            df[col] = df[col].str.replace('M', 'e6', regex=False).str.replace('B', 'e9', regex=False).str.replace('K',
                                                                                                                  'e3',
                                                                                                                  regex=False)
            df[col] = pd.to_numeric(df[col], errors='coerce')

    df.set_index('Date', inplace=True)
    df.sort_index(inplace=True)
    df.ffill(inplace=True)
    # Resample to daily frequency to fill in any missing days (like weekends).
    df = df.asfreq('D').ffill()
    print(f"Successfully loaded and cleaned data for {asset_name}.")
    return df[['Close', 'Volume']]



def engineer_features(df, asset_col_prefix, horizon=1):
    data = pd.DataFrame(index=df.index)
    price_col = asset_col_prefix + '_Close'
    volume_col = asset_col_prefix + '_Volume'

    if price_col not in df.columns or volume_col not in df.columns:
        return pd.DataFrame()

    data['price'] = df[price_col]
    data['volume'] = df[volume_col]

    for i in range(1, 6):
        data[f'price_lag_{i}'] = data['price'].shift(i)

    windows = [5, 10, 20]
    for w in windows:
        data[f'price_sma_{w}'] = data['price'].rolling(window=w).mean()
        data[f'price_ema_{w}'] = data['price'].ewm(span=w, adjust=False).mean()
        data[f'price_volatility_{w}'] = data['price'].rolling(window=w).std()

    for i in range(1, 4):
        data[f'volume_lag_{i}'] = data['volume'].shift(i)
    for w in windows:
        data[f'volume_sma_{w}'] = data['volume'].rolling(window=w).mean()

    delta = data['price'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    data['rsi'] = 100 - (100 / (1 + rs))

    data['target'] = data['price'].shift(-horizon)

    data.dropna(inplace=True)
    return data


# loading all asset data, combines, and prepares it for the simulation
def prepare_simulation_data(start_date_str, end_date_str):
    gold_path = os.path.join(SCRIPT_DIR, 'data/Gold.csv')
    btc_path = os.path.join(SCRIPT_DIR, 'data/Bitcoin.csv')
    eth_path = os.path.join(SCRIPT_DIR, 'data/Ethereum.csv')

    gold_df = load_and_clean_data(gold_path, 'Gold')
    btc_df = load_and_clean_data(btc_path, 'Bitcoin')
    eth_df = load_and_clean_data(eth_path, 'Ethereum')

    if gold_df is None or btc_df is None or eth_df is None:
        raise Exception("Failed to load one or more datasets.")

    gold_df.columns = ['Gold_' + col for col in gold_df.columns]
    btc_df.columns = ['BTC_' + col for col in btc_df.columns]
    eth_df.columns = ['ETH_' + col for col in eth_df.columns]

    combined_df = pd.concat([gold_df, btc_df, eth_df], axis=1)
    combined_df.ffill(inplace=True)

    weekly_df = combined_df.resample('W-MON').last()

    end_date = datetime.strptime(end_date_str, '%Y-%m-%d')
    weekly_df = weekly_df[weekly_df.index <= end_date + timedelta(weeks=4)]

    weekly_df.dropna(inplace=True)
    print("\nCombined and resampled weekly data:")
    print(weekly_df.head())
    return weekly_df


# Prepares a data file (.dzn) for LP regression model
def create_dzn_for_lp_regression(data_df, lambda_val, dzn_path):

    if data_df.empty:
        print(f"Warning: Cannot create DZN file from empty dataframe.")
        return None, None, None

    y_series = data_df['target']
    X_df = data_df.drop(columns=['price', 'volume', 'target'])

    y_min, y_max = y_series.min(), y_series.max()
    y_range = y_max - y_min if y_max > y_min else 1
    y_normalized = (y_series - y_min) / y_range

    X_normalized = (X_df - X_df.mean()) / X_df.std().replace(0, 1)
    X_normalized.fillna(0, inplace=True)

    dzn_content = f"""N = {len(y_normalized)};
M = {X_normalized.shape[1]};
lambda = {lambda_val};
y = {y_normalized.tolist()};
X = [|"""
    for i, row in enumerate(X_normalized.values):
        dzn_content += ', '.join(map(str, row))
        if i < len(X_normalized.values) - 1:
            dzn_content += '|\n'
    dzn_content += "|];"

    with open(dzn_path, 'w') as f:
        f.write(dzn_content)

    last_features_normalized = X_normalized.iloc[-1].values
    return last_features_normalized, y_min, y_range
