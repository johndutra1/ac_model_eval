# Import necessary libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from sklearn.svm import SVR
from math import radians, cos, sin, sqrt, atan2
import json
import requests
import time
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor

# Update haversine to handle vectorized operations
def haversine(lat1, lon1, lat2, lon2):
    R = 6371  # Earth radius in kilometers
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return R * c

# Load and clean the dataset
def load_and_clean_data(file_path):
    # Read the CSV file
    df = pd.read_csv(file_path)

    # Convert timestamps to datetime
    df['created_at'] = pd.to_datetime(df['created_at'])
    df['sensor_created_at'] = pd.to_datetime(df['sensor_created_at'])

    # Split location into latitude and longitude
    df[['latitude', 'longitude']] = df['location'].str.split(',', expand=True).astype(float)

    # Sort by timestamp and drop duplicates
    df = df.sort_values(by='created_at').drop_duplicates()

    # Handle missing values by imputing with column means
    df.fillna(df.mean(numeric_only=True), inplace=True)

    return df

# Engineer features
def engineer_features(df, reference_point):
    # Extract hour and day of the week
    df['hour'] = df['created_at'].dt.hour
    df['day_of_week'] = df['created_at'].dt.dayofweek

    # Convert direction to numeric
    df['direction'] = df['direction'].astype('category').cat.codes

    # Calculate distance from reference point
    df['distance_from_reference'] = df.apply(
        lambda row: haversine(reference_point[0], reference_point[1], row['latitude'], row['longitude']), axis=1
    )

    return df

# Add more engineered features to the dataset
def engineer_additional_features(df):
    """
    Add additional engineered features to the dataset.

    Parameters:
        df (pd.DataFrame): The dataset.

    Returns:
        pd.DataFrame: The dataset with additional features.
    """
    # Add interaction terms
    df['hour_day_interaction'] = df['hour'] * df['day_of_week']

    # Add squared terms for non-linear relationships
    df['distance_squared'] = df['distance_from_reference'] ** 2
    df['vehiclecount_squared'] = df['vehiclecount'] ** 2

    # Add rolling averages for smoothing
    df['vehiclecount_rolling_mean'] = df['vehiclecount'].rolling(window=3, min_periods=1).mean()

    return df

# Cache API responses to speed up repeated calls
@lru_cache(maxsize=None)
def fetch_weather_data(lat, lon, date):
    """
    Fetch historical weather data for a given location and date, with caching.

    Parameters:
        lat (float): Latitude of the location.
        lon (float): Longitude of the location.
        date (str): Date in 'YYYY-MM-DD' format.

    Returns:
        dict: A dictionary containing temperature and precipitation.
    """
    # Example API call (replace with actual API details)
    api_key = "782428cc11814482b39202442253011"
    url = f"https://api.weatherapi.com/v1/history.json?key={api_key}&q={lat},{lon}&dt={date}"

    response = requests.get(url)
    if response.status_code == 200:
        data = response.json()
        # Extract temperature and precipitation (adjust based on API response structure)
        temperature = data['forecast']['forecastday'][0]['day']['avgtemp_c']
        precipitation = data['forecast']['forecastday'][0]['day']['totalprecip_mm']
        return {"temperature": temperature, "precipitation": precipitation}
    else:
        return {"temperature": None, "precipitation": None}

@lru_cache(maxsize=None)
def fetch_holiday_data(date):
    """
    Check if a given date is a holiday using an external API, with caching.

    Parameters:
        date (str): Date in 'YYYY-MM-DD' format.

    Returns:
        bool: True if the date is a holiday, False otherwise.
    """
    # Example API call (replace with actual API details)
    api_key = "0263985e-4c12-40e1-9314-6645c3474f24"
    url = f"https://holidayapi.com/v1/holidays?key={api_key}&country=US&year={date[:4]}&month={date[5:7]}&day={date[8:]}"

    response = requests.get(url)
    if response.status_code == 200:
        data = response.json()
        return len(data['holidays']) > 0
    else:
        return False

# Batch API requests for weather data
def fetch_weather_data_batch(lat_lon_date):
    """
    Fetch weather data for a batch of unique (latitude, longitude, date) combinations.

    Parameters:
        lat_lon_date (list): A list of tuples (lat, lon, date).

    Returns:
        dict: A dictionary mapping (lat, lon, date) to weather data.
    """
    api_key = "782428cc11814482b39202442253011"
    results = {}

    def fetch_single_weather(lat, lon, date):
        url = f"https://api.weatherapi.com/v1/history.json?key={api_key}&q={lat},{lon}&dt={date}"
        response = requests.get(url)
        if response.status_code == 200:
            data = response.json()
            temperature = data['forecast']['forecastday'][0]['day']['avgtemp_c']
            precipitation = data['forecast']['forecastday'][0]['day']['totalprecip_mm']
            results[(lat, lon, date)] = {"temperature": temperature, "precipitation": precipitation}
        else:
            results[(lat, lon, date)] = {"temperature": None, "precipitation": None}

    # Use ThreadPoolExecutor for parallel API calls
    with ThreadPoolExecutor(max_workers=5) as executor:
        executor.map(lambda args: fetch_single_weather(*args), lat_lon_date)

    return results

# Batch API requests for holiday data
def fetch_holiday_data_batch(dates):
    """
    Fetch holiday data for a batch of unique dates.

    Parameters:
        dates (list): A list of unique dates in 'YYYY-MM-DD' format.

    Returns:
        dict: A dictionary mapping dates to holiday status.
    """
    api_key = "0263985e-4c12-40e1-9314-6645c3474f24"
    results = {}

    def fetch_single_holiday(date):
        url = f"https://holidayapi.com/v1/holidays?key={api_key}&country=US&year={date[:4]}&month={date[5:7]}&day={date[8:]}"
        response = requests.get(url)
        if response.status_code == 200:
            data = response.json()
            results[date] = len(data['holidays']) > 0
        else:
            results[date] = False

    # Use ThreadPoolExecutor for parallel API calls
    with ThreadPoolExecutor(max_workers=5) as executor:
        executor.map(fetch_single_holiday, dates)

    return results

# Mock API calls for faster testing
def mock_fetch_weather_data(lat, lon, date):
    """
    Simulate weather data for testing.

    Parameters:
        lat (float): Latitude of the location.
        lon (float): Longitude of the location.
        date (str): Date in 'YYYY-MM-DD' format.

    Returns:
        dict: Simulated weather data.
    """
    return {"temperature": 25.0, "precipitation": 5.0}

def mock_fetch_holiday_data(date):
    """
    Simulate holiday data for testing.

    Parameters:
        date (str): Date in 'YYYY-MM-DD' format.

    Returns:
        bool: Simulated holiday status.
    """
    return False

# Add a flag to enable testing mode
TEST_MODE = False

if TEST_MODE:
    fetch_weather_data = mock_fetch_weather_data
    fetch_holiday_data = mock_fetch_holiday_data

    # Limit the dataset size for testing
    def limit_dataset_for_testing(df, max_rows=1000):
        return df.head(max_rows)

# Add contextual features using batched API requests
def add_contextual_features_with_batched_apis(df):
    """
    Add weather and holiday data to the dataset using batched API requests.

    Parameters:
        df (pd.DataFrame): The dataset.

    Returns:
        pd.DataFrame: The dataset with additional contextual features.
    """
    # Prepare unique (latitude, longitude, date) combinations for weather data
    lat_lon_date = df[['latitude', 'longitude', 'created_at']]
    lat_lon_date['date'] = lat_lon_date['created_at'].dt.strftime('%Y-%m-%d')
    unique_lat_lon_date = lat_lon_date.drop_duplicates(subset=['latitude', 'longitude', 'date'])

    # Fetch weather data in batches
    weather_data = fetch_weather_data_batch(unique_lat_lon_date[['latitude', 'longitude', 'date']].itertuples(index=False, name=None))

    # Map weather data back to the dataframe
    df['date'] = df['created_at'].dt.strftime('%Y-%m-%d')
    df['weather'] = df.apply(lambda row: weather_data.get((row['latitude'], row['longitude'], row['date']), {"temperature": None, "precipitation": None}), axis=1)
    df['temperature'] = df['weather'].apply(lambda x: x['temperature'])
    df['precipitation'] = df['weather'].apply(lambda x: x['precipitation'])
    df.drop(columns=['weather'], inplace=True)

    # Ensure numeric types for weather data
    df['temperature'] = pd.to_numeric(df['temperature'], errors='coerce')
    df['precipitation'] = pd.to_numeric(df['precipitation'], errors='coerce')

    # Fetch holiday data in batches
    unique_dates = df['date'].drop_duplicates().tolist()
    holiday_data = fetch_holiday_data_batch(unique_dates)

    # Map holiday data back to the dataframe
    df['is_holiday'] = df['date'].apply(lambda x: holiday_data.get(x, False))

    # Add weekend feature
    df['is_weekend'] = df['created_at'].dt.dayofweek >= 5  # Boolean for weekend

    return df.drop(columns=['date'])

# Select multiple data points with significant geographic distance
def select_multiple_distant_points(df, num_points=5):
    """
    Select multiple data points with significant geographic distance.

    Parameters:
        df (pd.DataFrame): The dataset.
        num_points (int): The number of distant points to select.

    Returns:
        pd.DataFrame: A subset of data points.
    """
    # Calculate pairwise distances from the first point
    df['distance_from_first'] = haversine(
        df.iloc[0]['latitude'], df.iloc[0]['longitude'], df['latitude'], df['longitude']
    )

    # Select the top `num_points` farthest points
    distant_points = df.nlargest(num_points, 'distance_from_first')

    return distant_points

# Train and evaluate models
def train_and_evaluate_models(df):
    features = ['latitude', 'longitude', 'hour', 'day_of_week', 'direction', 'vehiclecount', 'distance_from_reference',
                'hour_day_interaction', 'distance_squared', 'vehiclecount_squared', 'vehiclecount_rolling_mean',
                'temperature', 'precipitation', 'is_holiday', 'is_weekend']
    target = 'peakspeed'

    X = df[features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Standardize features for SVR
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Model A: XGBoost
    model_a = XGBRegressor(random_state=42)
    model_a.fit(X_train, y_train)
    y_pred_a = model_a.predict(X_test)
    xgboost_mae = mean_absolute_error(y_test, y_pred_a)
    xgboost_rmse = np.sqrt(mean_squared_error(y_test, y_pred_a))

    # Model B: SVR
    model_b = SVR()
    model_b.fit(X_train_scaled, y_train)
    y_pred_b = model_b.predict(X_test_scaled)
    svr_mae = mean_absolute_error(y_test, y_pred_b)
    svr_rmse = np.sqrt(mean_squared_error(y_test, y_pred_b))

    # Print regression metrics
    performance = {
        "xgboost_mae": xgboost_mae,
        "xgboost_rmse": xgboost_rmse,
        "svr_mae": svr_mae,
        "svr_rmse": svr_rmse
    }
    print(json.dumps(performance, indent=4))

# Redefine the log function at the end of the script
def log(message):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}")

# Add a completion log
log("Script completed successfully.")

# Define missing variables and ensure imports
file_path = "week_2025-11-10.csv"  # Path to the dataset
reference_point = (37.7749, -122.4194)  # Example: San Francisco

def time_stratified_sample(df, per_hour=200):
    """
    Perform time-stratified sampling to ensure a well-distributed dataset across time.

    Parameters:
        df (pd.DataFrame): The original dataset.
        per_hour (int): Maximum number of samples to keep per hour.

    Returns:
        pd.DataFrame: The time-stratified sampled dataset.
    """
    df = df.copy()
    df['hour_bucket'] = df['created_at'].dt.floor('H')
    sampled = (
        df.groupby('hour_bucket')
          .apply(lambda x: x.sample(min(len(x), per_hour), random_state=42))
          .reset_index(drop=True)
    )
    return sampled.drop(columns=['hour_bucket'])

log("Loading and cleaning data...")
df_full = load_and_clean_data(file_path)

log("Engineering features...")
df_features = engineer_features(df_full, reference_point)
df_features = engineer_additional_features(df_features)
df_features = add_contextual_features_with_batched_apis(df_features)

log("Performing time-stratified sampling for modeling...")
df_sampled = time_stratified_sample(df_features, per_hour=200)

log("Training and evaluating models...")
train_and_evaluate_models(df_sampled)

log("Selecting multiple data points with significant geographic distance...")
df_distant_points = select_multiple_distant_points(df_features, num_points=5)
log("Selected Data Points:")
print(df_distant_points[['latitude', 'longitude', 'peakspeed']])

# Updated "Making predictions" section to use the full feature set
pred_features = [
    'latitude', 'longitude', 'hour', 'day_of_week', 'direction',
    'vehiclecount', 'distance_from_reference',
    'hour_day_interaction', 'distance_squared', 'vehiclecount_squared',
    'vehiclecount_rolling_mean', 'temperature', 'precipitation',
    'is_holiday', 'is_weekend'
]

# XGBoost predictions
log("Making predictions with XGBoost...")
model_a = XGBRegressor(random_state=42)
model_a.fit(df_sampled[pred_features], df_sampled['peakspeed'])
y_pred_a = model_a.predict(df_distant_points[pred_features])

# SVR predictions with scaling
log("Making predictions with SVR...")
scaler = StandardScaler()
df_sampled_scaled_pred = scaler.fit_transform(df_sampled[pred_features])
df_distant_points_scaled_pred = scaler.transform(df_distant_points[pred_features])

model_b = SVR()
model_b.fit(df_sampled_scaled_pred, df_sampled['peakspeed'])
y_pred_b = model_b.predict(df_distant_points_scaled_pred)

# Log predictions
log("Model Predictions:")
print("XGBoost Predictions:", y_pred_a)
print("SVR Predictions:", y_pred_b)
print("Actual Values:", df_distant_points['peakspeed'].values)