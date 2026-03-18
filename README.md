# Traffic Truth: LLM Traffic Auditor

A diagnostic tool that validates Google Maps traffic predictions against real-world "Ground Truth" data sources (CCTV Camera Feeds and TomTom Road Sensors) using LLMs.

## 📐 Technical Design
![Traffic Truth Architecture](https://docs.google.com/drawings/d/1wPwX8Zc__B0KKDSFIHoTnQJH5ztQn3sA9G-Rb-tYd7k/export/png)

## 🎯 Goal
The goal of this project is to identify **"Ghost Jams"** (Google reports traffic where none exists) or **"Blind Spots"** (Google misses a crash or bottleneck) by cross-referencing three independent data layers:
1.  **Google Routes API**: Current predicted congestion rating (1-10).
2.  **NYC 511 CCTV**: Visual verification via Vision LLM analysis of live traffic cameras.
3.  **TomTom Flow API**: Real-time road sensor data comparing current speed vs. free-flow speed.
4.  **Backup ML Model**: Location and time-aware prediction fallback when sensor confidence is low.

## 🚀 Quick Start

### 1. Prerequisites
- Python 3.8+
- API Keys for:
    - **Google Maps** (Routes API)
    - **TomTom** (Traffic Flow API)
    - **511NY** (CCTV Camera API)
    - **OpenAI/Anthropic** (For the LLM Judge)

### 2. Installation
```bash
pip install -r requirements.txt
```

### 3. Setup
Create a `.env` file in the root directory:
```env
OPENAI_API_KEY=your_openai_key
ANTHROPIC_API_KEY=your_anthropic_key
GEMINI_API_KEY=your_gemini_key
GOOGLE_MAPS_API_KEY=your_google_maps_key
TOMTOM_API_KEY=your_tomtom_key
NY511_API_KEY=your_511ny_key
```

### 4. Usage
Run the LLM Judge by providing a coordinate stream (JSON list of lat/lon pairs):

```bash
python llm_judge.py --coords "[[40.75, -73.98], [40.76, -73.99]]"
```

### 5. Project Structure (Flat)
- `llm_judge.py`: The main orchestrator (Parallel execution, LLM Reasoning, & DB logging).
- `route_api.py`: Fetches Google Maps congestion reports.
- `nyc_camera_image.py`: CCTV discovery and Vision LLM analysis (3-frame temporal analysis).
- `realtime_flow.py`: Real-time speed data from TomTom Flow.
- `ml_model.py`: Backup ML model for congestion prediction when sensors have low confidence.
- `coords.py`: Shared `Coords` dataclass.
- `models.py`: Central LLM model constants.
- `schema.sql`: Database schema for storing audit results.

## ✨ Key Features
- **Parallel Execution**: Fetches data from all sources simultaneously for low latency.
- **Triangulated Validation**: Uses a semantic rubric to compare Google's rating against visual, sensor, and ML ground truth.
- **Multi-Model Support**: Powered by LiteLLM with automatic fallbacks (GPT-4o -> Claude -> Gemini).
- **Temporal Vision Analysis**: Uses a 60-second frame burst to distinguish between signal lights, moving traffic, and parked cars.
- **Continuous Learning**: The backup ML model retrains automatically as new audit data is added.
- **Audit Logging**: Automatically saves results to a local SQLite database (`traffic_truth.db`) with precise timestamps and holiday awareness.
