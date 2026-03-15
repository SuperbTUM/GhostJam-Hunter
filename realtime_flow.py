import requests
import os
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.getenv("TOMTOM_API_KEY")

def get_realtime_congestion(lat, lon):
    """
    Fetches real-time traffic flow for a specific coordinate.
    Returns a congestion percentage (0% = Free Flow, 100% = Standstill).
    """
    url = f"https://api.tomtom.com/traffic/services/4/flowSegmentData/relative-speed/10/json?key={API_KEY}&point={lat},{lon}"
    
    try:
        response = requests.get(url)
        data = response.json()
        
        flow = data.get("flowSegmentData", {})
        current_speed = flow.get("currentSpeed", 0)
        free_flow_speed = flow.get("freeFlowSpeed", 1) # Prevent div by zero
        
        # Calculate congestion: 0% is perfect, 100% is blocked
        # Formula: 1 - (Current / FreeFlow)
        congestion_index = max(0, 1 - (current_speed / free_flow_speed))
        congestion_percentage = round(congestion_index * 100, 1)
        
        return {
            "current_speed": current_speed,
            "free_flow_speed": free_flow_speed,
            "congestion_percentage": congestion_percentage,
            "confidence": flow.get("confidence", 0)
        }
    except Exception as e:
        print(f"Error fetching TomTom Flow: {e}")
        return None

# Example Usage
if __name__ == "__main__":
    # Test NYC coordinates
    result = get_realtime_congestion(40.75, -73.98)
    print(f"Real-time Congestion: {result['congestion_percentage']}% (Speed: {result['current_speed']} vs Free: {result['free_flow_speed']})")
