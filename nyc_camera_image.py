import requests
import litellm
import os
import time
import math
from dotenv import load_dotenv
from models import VISION_MODEL

load_dotenv()
API_KEY = os.getenv("NY511_API_KEY")

def haversine(lat1, lon1, lat2, lon2):
    """Calculate the distance between two points in miles."""
    R = 3958.8 
    dLat, dLon = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dLat/2)**2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dLon/2)**2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))

def get_closest_camera(my_lat, my_lon):
    """Finds the nearest 511NY camera to the given coordinates."""
    url = f"https://511ny.org/api/getcameras?key={API_KEY}&format=json"
    try:
        response = requests.get(url)
        cameras = response.json()
        
        # Sort cameras by distance
        closest = min(cameras, key=lambda c: haversine(my_lat, my_lon, float(c['Latitude']), float(c['Longitude'])))
        
        distance = haversine(my_lat, my_lon, float(closest['Latitude']), float(closest['Longitude']))
        print(f"Closest Camera found: {closest['Name']} ({distance:.2f} miles away)")
        
        return {
            "image_url": closest.get('Url'),
            "video_url": closest.get('VideoUrl'),
            "name": closest.get('Name')
        }
    except Exception as e:
        print(f"Error fetching camera list: {e}")
        return None

def get_visual_truth(camera_data, frames=3, interval=30):
    """
    Fetches a burst of images over a longer window (e.g., 60s) to wait out signal lights.
    Uses 'Signal-Aware Temporal Analysis' to distinguish between red lights and traffic jams.
    """
    if not camera_data:
        return "No camera data available."

    image_url = camera_data.get("image_url")
    video_url = camera_data.get("video_url")

    if video_url:
        print(f"Video Stream available at: {video_url}")

    print(f"Capturing {frames} frames over {interval * (frames-1)}s to account for signal cycles...")
    
    # Prepare the multi-modal message content
    message_content = [
        {
            "type": "text", 
            "text": """Analyze these sequential images taken 30 seconds apart (60s total). 
            Your goal is to distinguish between a RED LIGHT and a TRAFFIC JAM in the TRAVEL LANES.
            
            DIRECTIONS:
            1. IDENTIFY THE CYCLE: If vehicles are stationary in Frame 1 but have entirely cleared or shifted significantly by Frame 3, it was a SIGNAL LIGHT (Status: CLEAR/FLOWING).
            2. LOOK FOR PLATOONS: If the same vehicles are in the exact same spot in ALL frames across the full 60 seconds, it is likely a TRAFFIC JAM or extreme congestion (Status: JAMMED).
            3. IGNORE PARKED CARS: Vehicles at the very edge of the road that never move are parked; ignore them.
            4. CROSS-TRAFFIC CUE: If you see cars moving on the perpendicular cross-street, the main road likely has a red light.
            
            Provide a one-sentence summary in the format: 'View shows [counts] in travel lanes, flow is [Status] (Logic: [Signal vs Jam reasoning]).'"""
        }
    ]

    for i in range(frames):
        # Correctly append timestamp based on existing query parameters
        separator = "&" if "?" in image_url else "?"
        timestamped_url = f"{image_url}{separator}t={time.time()}"
        message_content.append({
            "type": "image_url", 
            "image_url": {"url": timestamped_url}
        })
        
        if i < frames - 1:
            time.sleep(interval)

    try:
        response = litellm.completion(
            model=VISION_MODEL, 
            messages=[{"role": "user", "content": message_content}]
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"Vision LLM Error: {e}")
        return "Error analyzing visual traffic data."

# Example Execution
if __name__ == "__main__":
    # Test with NYC coordinates
    camera_info = get_closest_camera(40.75, -73.98)
    if camera_info:
        description = get_visual_truth(camera_info)
        print(f"\n[Vision Result]: {description}")
