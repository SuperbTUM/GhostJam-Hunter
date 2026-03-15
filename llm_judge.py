import argparse
import concurrent.futures
import json
import os
import sqlite3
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
    
    Args:
        google_rating: 1-10 float from Google Maps API.
        start_gt: GroundTruth for the origin point.
        end_gt: GroundTruth for the destination point.
    """
    google_semantic = get_traffic_rubric(google_rating)
    
    prompt = f"""
    You are a Traffic Auditor. Compare the Map Prediction (which covers a whole road segment) 
    against Real-World Ground Truth sampled at the START and END of that segment.
    
    PREDICTION:
    - Google Maps Route-Wide Rating: {google_semantic}
    
    GROUND TRUTH (START POINT):
    - Camera: "{start_gt.camera_desc}"
    - Sensor: {start_gt.sensor_val}% Congestion
    
    GROUND TRUTH (END POINT):
    - Camera: "{end_gt.camera_desc}"
    - Sensor: {end_gt.sensor_val}% Congestion
    
    YOUR TASK:
    - Determine if Google's route-wide rating is fair.
    - If EITHER the start or end shows heavy traffic, Google's high rating is likely ACCURATE.
    - If BOTH start and end show clear roads but Google reports a jam, it is a "GHOST_JAM".
    - If BOTH start and end show a jam but Google reports clear roads, it is a "BLIND_SPOT".
    - If they disagree (e.g., start is clear, end is jammed), Google's intermediate or high rating is likely ACCURATE.
    
    Provide your output in JSON format:
    {{
        "is_accurate": boolean,
        "corrected_rating": 1-10,
        "status": "ACCURATE" | "GHOST_JAM" | "BLIND_SPOT",
        "reasoning": "short explanation considering both anchor points"
    }}
    """
    
    response = completion(
        model=JUDGE_MODEL, 
        messages=[{"role": "user", "content": prompt}],
        fallbacks=JUDGE_FALLBACKS,
        response_format={"type": "json_object"} 
    )

    return response.choices[0].message.content

def save_to_db(args: argparse.Namespace, google_val: float, start_gt: GroundTruth, 
               end_gt: GroundTruth, judge_result: str, fetch_time: str):
    """Saves the audit result to a local SQLite database."""
    try:
        conn = sqlite3.connect("traffic_truth.db")
        cursor = conn.cursor()
        
        with open("schema.sql", "r") as f:
            cursor.executescript(f.read())
            
        data = json.loads(judge_result)
        
        combined_cam = f"START: {start_gt.camera_desc} | END: {end_gt.camera_desc}"
        avg_sensor = (start_gt.sensor_val + end_gt.sensor_val) / 2
        
        cursor.execute("""
            INSERT INTO traffic_audits (
                timestamp, my_lat, my_lon, dest_lat, dest_lon, 
                google_rating, sensor_congestion, camera_description, 
                is_accurate, corrected_rating, status, reasoning
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            fetch_time, args.my_lat, args.my_lon, args.dest_lat, args.dest_lon,
            google_val, avg_sensor, combined_cam,
            data.get("is_accurate"), data.get("corrected_rating"), 
            data.get("status"), data.get("reasoning")
        ))
        
        conn.commit()
        conn.close()
        print(f"\n✅ Result saved to database (Data fetched at: {fetch_time})")
    except Exception as e:
        print(f"\n❌ Database Error: {e}")

def fetch_google_maps(my_lat, my_lon, dest_lat, dest_lon):
    print("Fetching Google Maps Congestion Report...")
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
        cam_url = get_closest_camera(lat, lon)
        return get_visual_truth(cam_url)
    except Exception as e:
        print(f"Error fetching camera data for {label}: {e}")
        return "No visual data available."

def fetch_flow_data(lat, lon, label=""):
    print(f"Fetching Real-time Road Congestion for {label}...")
    try:
        realtime_data = get_realtime_congestion(lat, lon)
        if realtime_data:
            return realtime_data["congestion_percentage"]
        return 15.0
    except Exception as e:
        print(f"Error fetching flow data for {label}: {e}")
        return 15.0

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate traffic truth using Google Maps, CCTV, and Sensors at Start/End.")
    parser.add_argument("--my_lat", type=float, default=40.75, help="Start Latitude")
    parser.add_argument("--my_lon", type=float, default=-73.98, help="Start Longitude")
    parser.add_argument("--dest_lat", type=float, default=40.76, help="End Latitude")
    parser.add_argument("--dest_lon", type=float, default=-73.99, help="End Longitude")

    args = parser.parse_args()
    fetch_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    print(f"Audit Area: {args.my_lat}, {args.my_lon} -> {args.dest_lat}, {args.dest_lon}\n")

    with concurrent.futures.ThreadPoolExecutor() as executor:
        f_google = executor.submit(fetch_google_maps, args.my_lat, args.my_lon, args.dest_lat, args.dest_lon)
        f_start_cam = executor.submit(fetch_camera_data, args.my_lat, args.my_lon, "START")
        f_start_flow = executor.submit(fetch_flow_data, args.my_lat, args.my_lon, "START")
        f_end_cam = executor.submit(fetch_camera_data, args.dest_lat, args.dest_lon, "END")
        f_end_flow = executor.submit(fetch_flow_data, args.dest_lat, args.dest_lon, "END")

        google_val = f_google.result()
        start_gt = GroundTruth(camera_desc=f_start_cam.result(), sensor_val=f_start_flow.result())
        end_gt = GroundTruth(camera_desc=f_end_cam.result(), sensor_val=f_end_flow.result())

    print(f"\n--- DATA COLLECTED ---")
    print(f"Google Maps: {google_val}/10 rating")
    print(f"START Ground Truth: {start_gt.sensor_val}% congestion | Camera: {start_gt.camera_desc}")
    print(f"END Ground Truth: {end_gt.sensor_val}% congestion | Camera: {end_gt.camera_desc}")

    print("\nStep 4: Running LLM Judge (Dual-Anchor Evaluation)...")
    result = evaluate_traffic_truth(google_rating=google_val, start_gt=start_gt, end_gt=end_gt)
    print(result)

    save_to_db(args, google_val, start_gt, end_gt, result, fetch_time)
