import argparse
import concurrent.futures
import json
import os
import sqlite3
import holidays
from dataclasses import dataclass
from datetime import datetime

# Third-party imports
from dotenv import load_dotenv
from litellm import completion

# Local module imports
from coords import Coords
from models import JUDGE_FALLBACKS, JUDGE_MODEL
from nyc_camera_image import get_closest_camera, get_visual_truth
from realtime_flow import get_realtime_congestion
from route_api import get_congestion_report
from ml_model import backup_predictor # Import Backup ML model

# Initialize environment
load_dotenv()
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")
os.environ["ANTHROPIC_API_KEY"] = os.getenv("ANTHROPIC_API_KEY")
os.environ["GEMINI_API_KEY"] = os.getenv("GEMINI_API_KEY")

@dataclass
class GroundTruth:
    """Container for ground truth data from visual and sensor sources."""
    camera_desc: str
    sensor_val: float
    sensor_confidence: float
    ml_backup_val: float
    is_holiday: bool # New flag

def get_traffic_rubric(rating: float) -> str:
    """Converts a 1-10 rating into a semantic description for the LLM."""
    if rating <= 2:
        return f"{rating}/10 (Clear: Free-flow speeds, no delays)"
    if rating <= 4:
        return f"{rating}/10 (Moderate: Slight slowing, but moving well)"
    if rating <= 7:
        return f"{rating}/10 (Heavy: Stop-and-go, significant delays)"
    return f"{rating}/10 (Standstill: Bumper-to-bumper, extreme delays)"

def evaluate_traffic_truth(google_rating: float, start_gt: GroundTruth, end_gt: GroundTruth) -> str:
    """
    Evaluates the accuracy of Google Maps traffic predictions using dual-anchor ground truth.
    Factoring in Holidays, Sensor Confidence + Backup ML.
    """
    google_semantic = get_traffic_rubric(google_rating)
    holiday_note = " (Note: TODAY IS A US HOLIDAY - Traffic patterns may be unusual)" if start_gt.is_holiday else ""
    
    prompt = f"""
    You are a Traffic Auditor. Compare the Map Prediction against Real-World Ground Truth.{holiday_note}
    
    PREDICTION:
    - Google Maps Route-Wide Rating: {google_semantic}
    
    GROUND TRUTH (START POINT):
    - Camera: "{start_gt.camera_desc}"
    - Sensor: {start_gt.sensor_val}% Congestion (Confidence: {start_gt.sensor_confidence * 100}%)
    - Backup ML Prediction: {start_gt.ml_backup_val:.1f}% Congestion (Location/Time/Holiday-aware)
    
    GROUND TRUTH (END POINT):
    - Camera: "{end_gt.camera_desc}"
    - Sensor: {end_gt.sensor_val}% Congestion (Confidence: {end_gt.sensor_confidence * 100}%)
    - Backup ML Prediction: {end_gt.ml_backup_val:.1f}% Congestion
    
    JUDGING RULES:
    1. FACTOR IN CONFIDENCE: If SENSOR CONFIDENCE is low (<50%), PRIORITIZE the Camera (Visual) analysis and the Backup ML Prediction.
    2. HOLIDAY AWARENESS: Holidays usually mean lighter urban traffic. If Google reports a jam on a holiday but the camera/ML show clear roads, be more skeptical of Google.
    3. GHOST_JAM: If Google reports a jam but both camera/sensor (high confidence) or camera/ML show clear roads.
    4. BLIND_SPOT: If camera shows a jam that isn't reflected in Google's rating.
    
    Provide your output in JSON format:
    {{
        "is_accurate": boolean,
        "corrected_rating": 1-10,
        "status": "ACCURATE" | "GHOST_JAM" | "BLIND_SPOT",
        "reasoning": "short explanation considering cameras, sensors, holiday status, and backup ML"
    }}
    """
    
    response = completion(
        model=JUDGE_MODEL, 
        messages=[{"role": "user", "content": prompt}],
        fallbacks=JUDGE_FALLBACKS,
        stream=True, 
        response_format={"type": "json_object"} 
    )

    full_response = ""
    print("\n[Judge Reasoning]: ", end="", flush=True)
    for chunk in response:
        content = chunk.choices[0].delta.content
        if content:
            print(content, end="", flush=True)
            full_response += content
    print() 
    return full_response

def init_db():
    """Ensures the database schema is initialized once."""
    try:
        conn = sqlite3.connect("traffic_truth.db")
        cursor = conn.cursor()
        if os.path.exists("schema.sql"):
            with open("schema.sql", "r") as f:
                cursor.executescript(f.read())
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"⚠️ Database Initialization Warning: {e}")

def save_to_db(start_lat: float, start_lon: float, end_lat: float, end_lon: float, 
               google_val: float, start_gt: GroundTruth, 
               end_gt: GroundTruth, judge_result: str, fetch_time: str):
    """Saves the audit result to a local SQLite database."""
    try:
        conn = sqlite3.connect("traffic_truth.db")
        cursor = conn.cursor()
        
        data = json.loads(judge_result)
        combined_cam = f"START: {start_gt.camera_desc} | END: {end_gt.camera_desc}"
        avg_sensor = (start_gt.sensor_val + end_gt.sensor_val) / 2
        
        cursor.execute("""
            INSERT INTO traffic_audits (
                timestamp, my_lat, my_lon, dest_lat, dest_lon, 
                google_rating, sensor_congestion, is_holiday, camera_description, 
                is_accurate, corrected_rating, status, reasoning
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            fetch_time, start_lat, start_lon, end_lat, end_lon,
            google_val, avg_sensor, int(start_gt.is_holiday), combined_cam,
            data.get("is_accurate"), data.get("corrected_rating"), 
            data.get("status"), data.get("reasoning")
        ))
        
        conn.commit()
        conn.close()
        print(f"✅ Result saved to database (Holiday: {start_gt.is_holiday})")
        
        # Live Training: Model retrains on the new data immediately
        # Using a non-blocking check: only retrain if enough new data is present
        backup_predictor.retrain()
    except Exception as e:
        print(f"❌ Database Error: {e}")

def fetch_google_maps(my_lat, my_lon, dest_lat, dest_lon):
    print(f"Fetching Google Maps Congestion Report...")
    try:
        route_report = get_congestion_report(
            Coords(latitude=my_lat, longitude=my_lon),
            Coords(latitude=dest_lat, longitude=dest_lon)
        )
        return route_report["google_maps_report"]["congestion_rating"]
    except Exception as e:
        print(f"Error fetching route report: {e}")
        return 5.0

def fetch_camera_data(lat, lon, label=""):
    print(f"Fetching Camera Description for {label}...")
    try:
        cam_info = get_closest_camera(lat, lon)
        if not cam_info:
            return "No camera found."
        desc = get_visual_truth(cam_info)
        return f"[{cam_info['name']}] {desc}"
    except Exception as e:
        print(f"Error fetching camera data for {label}: {e}")
        return "No visual data available."

def fetch_flow_data(lat, lon, label=""):
    print(f"Fetching Real-time Road Congestion for {label}...")
    try:
        realtime_data = get_realtime_congestion(lat, lon)
        if realtime_data:
            return realtime_data
        return {"congestion_percentage": 15.0, "confidence": 0.0}
    except Exception as e:
        print(f"Error fetching flow data for {label}: {e}")
        return {"congestion_percentage": 15.0, "confidence": 0.0}

def run_audit_segment(start_lat, start_lon, end_lat, end_lon, fetch_time):
    """Executes a single audit segment from start to end coordinates."""
    print(f"\n--- AUDITING SEGMENT: ({start_lat}, {start_lon}) -> ({end_lat}, {end_lon}) ---")
    
    us_holidays = holidays.US()
    is_holiday = datetime.now() in us_holidays

    with concurrent.futures.ThreadPoolExecutor() as executor:
        f_google = executor.submit(fetch_google_maps, start_lat, start_lon, end_lat, end_lon)
        f_start_cam = executor.submit(fetch_camera_data, start_lat, start_lon, "START")
        f_start_flow = executor.submit(fetch_flow_data, start_lat, start_lon, "START")
        f_end_cam = executor.submit(fetch_camera_data, end_lat, end_lon, "END")
        f_end_flow = executor.submit(fetch_flow_data, end_lat, end_lon, "END")

        google_val = f_google.result()
        
        start_flow = f_start_flow.result()
        start_ml_backup = backup_predictor.predict(start_lat, start_lon)
        start_gt = GroundTruth(
            camera_desc=f_start_cam.result(), 
            sensor_val=start_flow["congestion_percentage"],
            sensor_confidence=start_flow["confidence"],
            ml_backup_val=start_ml_backup,
            is_holiday=is_holiday
        )
        
        end_flow = f_end_flow.result()
        end_ml_backup = backup_predictor.predict(end_lat, end_lon)
        end_gt = GroundTruth(
            camera_desc=f_end_cam.result(), 
            sensor_val=end_flow["congestion_percentage"],
            sensor_confidence=end_flow["confidence"],
            ml_backup_val=end_ml_backup,
            is_holiday=is_holiday
        )

    print(f"\nData Collected:")
    print(f" - Google Maps: {google_val}/10")
    print(f" - START GT: {start_gt.sensor_val}% (Conf: {int(start_gt.sensor_confidence*100)}%) | ML Backup: {start_gt.ml_backup_val:.1f}% | Camera: {start_gt.camera_desc}")
    print(f" - END GT: {end_gt.sensor_val}% (Conf: {int(end_gt.sensor_confidence*100)}%) | ML Backup: {end_gt.ml_backup_val:.1f}% | Camera: {end_gt.camera_desc}")

    result = evaluate_traffic_truth(google_rating=google_val, start_gt=start_gt, end_gt=end_gt)
    
    save_to_db(start_lat, start_lon, end_lat, end_lon, 
               google_val, start_gt, end_gt, result, fetch_time)

if __name__ == "__main__":
    init_db() # Ensure DB is ready
    parser = argparse.ArgumentParser(description="Evaluate traffic truth using Google Maps, CCTV, and Sensors for a coordinate stream.")
    parser.add_argument("--coords", type=str, required=True, help="Stream of coordinates as JSON list of pairs: '[[lat1,lon1],[lat2,lon2],...]'")

    args = parser.parse_args()
    fetch_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    try:
        points = json.loads(args.coords)
        if not isinstance(points, list) or len(points) < 2:
            print("Error: --coords must be a JSON list with at least two points (e.g., '[[lat1,lon1],[lat2,lon2]]')")
        else:
            # Stream through consecutive pairs
            for i in range(len(points) - 1):
                run_audit_segment(points[i][0], points[i][1], points[i+1][0], points[i+1][1], fetch_time)
    except Exception as e:
        print(f"Error parsing coordinate stream: {e}")
