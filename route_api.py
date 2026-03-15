import requests
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

API_KEY = os.getenv("GOOGLE_MAPS_API_KEY")
from coords import Coords

def get_congestion_report(origin: Coords, dest: Coords):
    url = "https://routes.googleapis.com/directions/v2:computeRoutes"

    headers = {
        "Content-Type": "application/json",
        "X-Goog-Api-Key": API_KEY,
        "X-Goog-FieldMask": "routes.duration,routes.staticDuration,routes.legs.travelAdvisory.speedReadingIntervals"
    }

    payload = {
        "origin": {"location": {"latLng": {"latitude": origin.latitude, "longitude": origin.longitude}}},
        "destination": {"location": {"latLng": {"latitude": dest.latitude, "longitude": dest.longitude}}},
        "travelMode": "DRIVE",
        "routingPreference": "TRAFFIC_AWARE_OPTIMAL",
        "extraComputations": ["TRAFFIC_ON_POLYLINE"]
    }

    response = requests.post(url, json=payload, headers=headers).json()
    route = response['routes'][0]

    # Convert durations (format is "123s") to integers
    actual_sec = int(route['duration'][:-1])
    static_sec = int(route['staticDuration'][:-1])

    # Calculate 1-10 Rating
    rating = round((actual_sec / static_sec) * 2, 1) # Scaling factor adjusted for city traffic
    rating = min(10, max(1, rating)) # Clamp between 1 and 10

    # Extract segment-specific "Worst" congestion
    intervals = route['legs'][0]['travelAdvisory']['speedReadingIntervals']
    worst_segment = "NORMAL"
    if any(i.get('speed') == 'TRAFFIC_JAM' for i in intervals):
        worst_segment = "TRAFFIC_JAM"

    # Create the structured object for the LLM Judge
    return {
        "google_maps_report": {
            "congestion_rating": rating,
            "worst_segment_status": worst_segment,
            "delay_minutes": round((actual_sec - static_sec) / 60, 1),
            "raw_data_summary": f"Trip is taking {actual_sec}s vs ideal {static_sec}s"
        }
    }

# Example usage
# report = get_congestion_report({"latitude": 40.75, "longitude": -73.98}, ...)