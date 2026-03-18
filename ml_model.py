import sqlite3
import pandas as pd
import numpy as np
import os
import holidays
from datetime import datetime
from sklearn.ensemble import RandomForestRegressor

class BackupCongestionPredictor:
    """
    ML Model to predict congestion % when TomTom sensor confidence is low.
    Incorporates Holiday patterns for more accurate predictions.
    """
    def __init__(self, db_path="traffic_truth.db"):
        self.db_path = db_path
        self.us_holidays = holidays.US()
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.is_trained = False
        self._train_from_history()

    def retrain(self):
        """Public method to retrain the model on updated DB data."""
        self._train_from_history()

    def _train_from_history(self):
        """Loads and trains on historical truth, including holiday features."""
        if not os.path.exists(self.db_path):
            return

        try:
            conn = sqlite3.connect(self.db_path)
            # Fetch is_holiday if column exists; fallback if not
            query = "SELECT my_lat, my_lon, sensor_congestion, corrected_rating, status, timestamp, is_holiday FROM traffic_audits"
            df = pd.read_sql_query(query, conn)
            conn.close()

            if len(df) < 5:
                return

            # Feature Engineering
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df['hour'] = df['timestamp'].dt.hour
            df['day_of_week'] = df['timestamp'].dt.dayofweek
            # Ensure is_holiday is numeric
            df['is_holiday'] = df['is_holiday'].astype(int)

            # Label Selection (Same logic as before)
            df['target_congestion'] = df.apply(
                lambda row: row['sensor_congestion'] if row['status'] == 'ACCURATE' 
                else (max(0, row['corrected_rating'] - 1) / 9.0) * 100.0, 
                axis=1
            )

            X = df[['my_lat', 'my_lon', 'hour', 'day_of_week', 'is_holiday']]
            y = df['target_congestion']

            self.model.fit(X, y)
            self.is_trained = True
            print(f"📊 ML Retrained: holiday-aware patterns active ({len(df)} segments).")
        except Exception as e:
            print(f"⚠️ ML Training Error: {e}")

    def predict(self, lat, lon):
        """Predicts congestion % factoring in location, time, and holidays."""
        now = datetime.now()
        hour = now.hour
        day_of_week = now.weekday()
        is_holiday = int(now in self.us_holidays)

        if not self.is_trained:
            # Holiday heuristic: Clear roads on holidays except for major travel hubs
            if is_holiday:
                return 10.0
            if (8 <= hour <= 10) or (16 <= hour <= 19):
                return 50.0
            return 15.0

        features = pd.DataFrame([[lat, lon, hour, day_of_week, is_holiday]], 
                                columns=['my_lat', 'my_lon', 'hour', 'day_of_week', 'is_holiday'])
        prediction = self.model.predict(features)[0]
        return round(float(prediction), 1)

# Global instance
backup_predictor = BackupCongestionPredictor()
