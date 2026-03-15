import requests
import litellm
import os
from dotenv import load_dotenv
from models import VISION_MODEL

load_dotenv()
API_KEY = os.getenv("NY511_API_KEY")
# 1. Fetch the Camera URL from 511NY
import math

def haversine(lat1, lon1, lat2, lon2):
    # Calculate the distance between two points in miles
    R = 3958.8 
    dLat, dLon = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dLat/2)**2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dLon/2)**2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))

def get_closest_camera(my_lat, my_lon):
    url = f"https://511ny.org/api/getcameras?key={API_KEY}&format=json"
    cameras = requests.get(url).json()
    
    # Sort cameras by distance to your current road segment
    closest = min(cameras, key=lambda c: haversine(my_lat, my_lon, float(c['Latitude']), float(c['Longitude'])))
    
    print(f"Closest Camera found: {closest['Name']} ({haversine(my_lat, my_lon, float(closest['Latitude']), float(closest['Longitude'])):.2f} miles away)")
    return closest['Url']

# 2. Get the Natural Description from Vision LLM
def get_visual_truth(image_url):
    response = litellm.completion(
        model=VISION_MODEL, 
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text", 
                        "text": "Describe the traffic in this image in one short sentence. Focus on vehicle counts and lane status. Use the format: 'View shows [counts] and [status].'"
                    },
                    {
                        "type": "image_url", 
                        "image_url": {"url": image_url}
                    }
                ]
            }
        ]
    )
    return response.choices[0].message.content

# Example Execution
# cam_url = get_camera_url("YOUR_511NY_KEY")
# description = get_visual_truth(cam_url)
# print(description) # Output: "View shows 1 parked delivery truck and 2 moving cars. Lanes are wide open."