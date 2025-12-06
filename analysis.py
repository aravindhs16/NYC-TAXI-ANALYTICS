import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
import os
# --- Configuration ---
DATA_PATH = os.path.join('data', 'nyc_taxi_synthetic.csv')
OUTPUT_DIR = 'output' # <--- THIS LINE IS CRUCIAL
os.makedirs('data', exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
if not os.path.exists('data'):
    os.makedirs('data')
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

def generate_data(n_samples=3000):
    """Generates synthetic NYC Taxi data if file doesn't exist."""
    print("Generating synthetic dataset...")
    np.random.seed(42)
    
    # 1. Date & Time
    base_dates = np.random.choice(pd.date_range('2023-01-01', '2023-01-31', freq='D'), n_samples)
    # Weighted hours (Rush hour peaks)
    weights = [2,1,1,1,2,5,15,25,20,15,10,10,10,10,15,20,25,30,25,15,10,5,3,2]
    probs = np.array(weights) / sum(weights)
    hours = np.random.choice(np.arange(24), n_samples, p=probs)
    pickup_times = pd.to_datetime(base_dates) + pd.to_timedelta(hours, unit='h')
    
    # 2. Locations (Clusters: Manhattan, JFK, Brooklyn)
    centers = [(40.7580, -73.9855), (40.6413, -73.7781), (40.6782, -73.9442)]
    cluster_idx = np.random.choice([0, 1, 2], n_samples, p=[0.6, 0.1, 0.3])
    
    lat_centers = np.array([c[0] for c in centers])
    lon_centers = np.array([c[1] for c in centers])
    
    pickup_lat = lat_centers[cluster_idx] + np.random.normal(0, 0.02, n_samples)
    pickup_lon = lon_centers[cluster_idx] + np.random.normal(0, 0.02, n_samples)
    
    # 3. Distance & Fare
    dropoff_lat = pickup_lat + np.random.normal(0, 0.05, n_samples)
    dropoff_lon = pickup_lon + np.random.normal(0, 0.05, n_samples)
    
    # Approx distance calc
    trip_distance = np.sqrt(((dropoff_lat-pickup_lat)*69)**2 + ((dropoff_lon-pickup_lon)*53)**2)
    fare_amount = 2.5 + 2.5 * trip_distance + np.random.normal(0, 2, n_samples)
    fare_amount = np.maximum(fare_amount, 2.5) # Minimum fare
    
    # Add Outliers (Surge anomalies)
    outliers = np.random.choice(n_samples, 20, replace=False)
    fare_amount[outliers] *= 4
    
    df = pd.DataFrame({
        'pickup_datetime': pickup_times,
        'pickup_latitude': pickup_lat,
        'pickup_longitude': pickup_lon,
        'trip_distance': trip_distance,
        'fare_amount': fare_amount
    })
    
    df.to_csv(DATA_PATH, index=False)
    print(f"Data saved to {DATA_PATH}")
    return df

def analyze_data(df):
    """Performs the 4-step surge analysis."""
    print("Starting Analysis...")
    
    # Feature Engineering
    df['pickup_datetime'] = pd.to_datetime(df['pickup_datetime'])
    df['hour'] = df['pickup_datetime'].dt.hour
    df['is_weekend'] = df['pickup_datetime'].dt.dayofweek >= 5
    
    # --- 1. Hourly Trip Density ---
    plt.figure(figsize=(10, 5))
    hourly_counts = df.groupby('hour').size()
    sns.barplot(x=hourly_counts.index, y=hourly_counts.values, color='skyblue')
    plt.title('Hourly Trip Density')
    plt.savefig(os.path.join(OUTPUT_DIR, '1_hourly_density.png'))
    plt.close()
    
    # --- 2. Geo Pickup Hotspots (K-Means) ---
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    df['cluster'] = kmeans.fit_predict(df[['pickup_latitude', 'pickup_longitude']])
    
    plt.figure(figsize=(10, 8))
    sns.scatterplot(x='pickup_longitude', y='pickup_latitude', hue='cluster', data=df, palette='viridis', alpha=0.6)
    plt.title('Geo Pickup Hotspots')
    plt.savefig(os.path.join(OUTPUT_DIR, '2_geo_hotspots.png'))
    plt.close()
    
    # --- 3. Distance vs Fare Outliers ---
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x='trip_distance', y='fare_amount', data=df, alpha=0.5)
    
    # Highlight outliers (Simple threshold for demo)
    high_fare = df[df['fare_amount'] > df['fare_amount'].quantile(0.99)]
    plt.scatter(high_fare['trip_distance'], high_fare['fare_amount'], color='red', label='Surge/Outliers')
    
    plt.title('Distance vs Fare (Anomaly Detection)')
    plt.legend()
    plt.savefig(os.path.join(OUTPUT_DIR, '3_fare_outliers.png'))
    plt.close()
    
    # --- 4. Weekend vs Weekday Patterns ---
    weekend = df[df['is_weekend']].groupby('hour').size()
    weekday = df[~df['is_weekend']].groupby('hour').size()
    
    # Normalize to compare patterns, not just volume
    weekend = weekend / weekend.sum()
    weekday = weekday / weekday.sum()
    
    plt.figure(figsize=(10, 6))
    plt.plot(weekend.index, weekend.values, label='Weekend', marker='o')
    plt.plot(weekday.index, weekday.values, label='Weekday', marker='x')
    plt.title('Weekend vs Weekday Surge Patterns')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(OUTPUT_DIR, '4_weekend_vs_weekday.png'))
    plt.close()
    
    print(f"Analysis complete. Check the '{OUTPUT_DIR}' folder for images.")

if __name__ == "__main__":
    # Check if data exists, else generate it
    if os.path.exists(DATA_PATH):
        print("Loading existing data...")
        df = pd.read_csv(DATA_PATH)
    else:
        df = generate_data()
        
    analyze_data(df)