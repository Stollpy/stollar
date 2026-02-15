# Stollar - Solar Reflection Simulator via Space Mirror

Simulator to compute optimal time windows for reflecting sunlight from an orbiting satellite to ground targets.

Inspired by [Reflect Orbital](https://www.reflectorbital.com/).

## Concept

A satellite equipped with a mirror can reflect sunlight toward specific points on Earth. This simulator computes **when** and **how** this reflection is geometrically possible.

```
     ☀️ Sun
      \
       \  incident ray
        \
         🛰️ Satellite (mirror)
        /
       /  reflected ray
      /
     🏠 Target (house)
```

## Architecture

```
stollar/
├── src/
│   ├── target.py      # Target class (ground position)
│   ├── satellite.py   # Satellite class (orbit, TLE)
│   ├── engine.py      # Simulation engine
│   └── main.py        # CLI entry point
├── tests/
│   └── test_validation.py
├── data/              # TLE cache and ephemeris
├── config.json        # Configuration
├── Dockerfile
└── requirements.txt
```

## Installation

### Option 1: Local Python

```bash
# Clone the project
cd stollar

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Run the simulation
python -m src.main --config config.json
```

### Option 2: Docker

```bash
# Build the image
docker build -t stollar .

# Run the simulation
docker run --rm -v $(pwd)/data:/app/data -v $(pwd)/results.json:/app/results.json stollar
```

## Configuration

Edit `config.json` to customize the simulation:

```json
{
  "simulation": {
    "start_time": "auto",           // "auto" = now, or ISO8601
    "duration_hours": 24,           // Simulation duration
    "min_elevation_degrees": 15,    // Horizon mask (atmosphere)
    "max_incidence_angle_degrees": 60  // Mirror dead zone
  },
  "targets": [
    {
      "name": "Paris",
      "latitude": 48.8566,
      "longitude": 2.3522,
      "altitude_m": 35
    }
  ],
  "satellites": {
    "source": "celestrak",          // or "manual"
    "url": "https://celestrak.org/...",
    "filter": ["ISS (ZARYA)"],      // Satellite names to keep
    "cache_hours": 24               // TLE cache duration
  }
}
```

## Algorithm

### Phase 1: Coarse Scan (60s)
For each minute of the simulated period:
1. **Eclipse Test**: Is the satellite in sunlight?
2. **Horizon Test**: Can the target see the satellite (elevation > 15°)?
3. **Geometry Test**: Is the reflection angle feasible (< 60°)?

### Phase 2: Refinement (1s)
For each detected window, recompute second by second to find exact boundaries.

## Output

```json
{
  "windows": [
    {
      "satellite": "ISS (ZARYA)",
      "target": "Paris",
      "start_utc": "2025-06-20T22:04:10Z",
      "end_utc": "2025-06-20T22:06:50Z",
      "duration_sec": 160,
      "max_elevation": 45.2,
      "best_incidence_angle": 25.0
    }
  ]
}
```

## Tests

```bash
# Run unit tests
python -m pytest tests/ -v

# Or with unittest
python -m unittest tests.test_validation -v
```

## Dependencies

- **Skyfield**: Astronomical calculations and orbital propagation
- **SGP4**: Orbit propagator (TLE)
- **NumPy**: Vector calculations
- **Rich**: Formatted output (optional)

## Limitations (V1)

- ❌ No modelling of mirror mechanical constraints (inertia, rotation speed)
- ❌ No atmospheric modelling (absorption, scattering)
- ❌ No weather (clouds)
- ✅ Pure geometry (visible yes/no)
- ✅ Multi-satellite / multi-target support

## License

MIT

## Credits

- Ephemeris: NASA JPL DE421
- TLE: CelesTrak / Space-Track
- Astronomical calculations: Skyfield (Brandon Rhodes)
