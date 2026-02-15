#!/usr/bin/env python3
"""
Quick test script to verify installation.

Usage: python scripts/quick_test.py
"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def test_imports():
    """Check that all imports work."""
    print("Test 1: Imports...")
    
    try:
        from src.target import Target
        from src.satellite import Satellite, TLEManager
        from src.engine import SimulationEngine
        print("  ✓ All modules imported")
        return True
    except ImportError as e:
        print(f"  ✗ Import error: {e}")
        return False

def test_target_creation():
    """Check target creation."""
    print("\nTest 2: Target creation...")
    
    from src.target import Target
    
    target = Target(
        name="Paris",
        latitude=48.8566,
        longitude=2.3522,
        altitude_m=35
    )
    
    print(f"  ✓ Target created: {target}")
    return True

def test_skyfield():
    """Check that Skyfield works."""
    print("\nTest 3: Skyfield and ephemeris...")
    
    try:
        from skyfield.api import load, Loader
        
        # Use data directory
        loader = Loader('./data')
        ts = loader.timescale()
        
        # Load ephemeris (auto-download if needed)
        print("  Loading de421.bsp (may take a few seconds)...")
        eph = loader('de421.bsp')
        
        earth = eph['earth']
        sun = eph['sun']
        
        # Compute Sun position now
        now = ts.now()
        sun_pos = earth.at(now).observe(sun).apparent()
        
        ra, dec, dist = sun_pos.radec()
        print(f"  ✓ Sun position: RA={ra}, Dec={dec}")
        print(f"  ✓ Earth-Sun distance: {dist.au:.4f} AU")
        
        return True
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return False

def test_tle_parsing():
    """Check TLE parsing."""
    print("\nTest 4: TLE parsing...")
    
    from src.satellite import Satellite
    from skyfield.api import load
    
    ts = load.timescale()
    
    # Sample TLE (ISS)
    iss_tle = """ISS (ZARYA)
1 25544U 98067A   24001.50000000  .00016717  00000-0  30000-3 0  9993
2 25544  51.6400 200.0000 0005000  90.0000 270.0000 15.50000000400000"""
    
    lines = iss_tle.strip().split('\n')
    sat = Satellite(name=lines[0], line1=lines[1], line2=lines[2], ts=ts)
    
    print(f"  ✓ Satellite: {sat.name}")
    print(f"  ✓ NORAD ID: {sat.norad_id}")
    print(f"  ✓ TLE epoch: {sat.epoch}")
    
    # Compute a position
    time = ts.utc(2024, 1, 1, 12, 0, 0)
    pos = sat.get_position_vector(time)
    
    import numpy as np
    altitude = np.linalg.norm(pos) - 6371  # Earth radius
    print(f"  ✓ Computed altitude: {altitude:.1f} km")
    
    return True

def test_geometry():
    """Check basic geometry calculations."""
    print("\nTest 5: Geometry calculations...")
    
    import numpy as np
    
    # Test bisector
    v1 = np.array([1.0, 0.0, 0.0])  # Sun direction
    v2 = np.array([0.0, 1.0, 0.0])  # Target direction
    
    # Normalized bisector
    bisector = (v1 + v2)
    bisector = bisector / np.linalg.norm(bisector)
    
    # Angle with each vector must be the same
    angle1 = np.degrees(np.arccos(np.dot(v1, bisector)))
    angle2 = np.degrees(np.arccos(np.dot(v2, bisector)))
    
    if abs(angle1 - angle2) < 0.001:
        print(f"  ✓ Bisector correct: {angle1:.2f}° from each vector")
        return True
    else:
        print(f"  ✗ Bisector error: {angle1}° vs {angle2}°")
        return False


def main():
    print("=" * 50)
    print("STOLLAR - Quick Installation Test")
    print("=" * 50)
    
    tests = [
        test_imports,
        test_target_creation,
        test_skyfield,
        test_tle_parsing,
        test_geometry,
    ]
    
    results = []
    for test in tests:
        try:
            results.append(test())
        except Exception as e:
            print(f"  ✗ Exception: {e}")
            results.append(False)
    
    print("\n" + "=" * 50)
    passed = sum(results)
    total = len(results)
    
    if passed == total:
        print(f"SUCCESS: {passed}/{total} tests passed")
        print("Installation is working!")
        return 0
    else:
        print(f"FAILED: {passed}/{total} tests passed")
        print("Check the errors above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
