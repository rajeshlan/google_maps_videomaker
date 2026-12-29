# Timeline Prompt Summarizer

A lightweight, zero-dependency Python script that condenses large Google Maps location exports into a short, paste-ready summary of your travel history—ideal for AI video prompts and 10-second map flyover clips.

## Features
- **Broad format support:** Parses modern on-device `Timeline.json` (`semanticSegments`) as well as legacy Google Takeout formats (`timelineObjects` and `locations`).
- **Smart trip clustering:** Groups nearby stops into city hubs (18 km radius), detects your home base, splits multi-trip gaps, and filters unrealistic GPS teleport jumps.
- **Compact output:** Reports date span, total tracked distance, top transport modes, most-visited cities by time spent, major trips (50+ km from base), and a trimmed chronological route sequence.
- **Privacy-conscious geocoding:** Resolves city/state labels via OpenStreetMap Nominatim (top 20 clustered centroids only, at 1 req/sec), or skip network requests entirely with `--no-geocode`.
- **Standard library only:** No `pip install` required.

## Usage
```powershell
# With city/state names via OpenStreetMap Nominatim
python summarize_timeline.py Timeline.json
#run with streamlit and upload the takeout.zip / timeline.json
streamlit run code.py --server.maxUploadSize=2048

# Offline mode (rounded coordinates only)
python code.py Timeline.json --no-geocode
