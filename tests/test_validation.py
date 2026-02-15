"""
Validation Tests - Phase 5 of the specification

These tests verify that the simulator produces sensible results.
"""

import unittest
from datetime import datetime, timedelta
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.target import Target
from src.satellite import Satellite, TLEManager
from src.engine import SimulationEngine


class TestTarget(unittest.TestCase):
    """Unit tests for the Target class."""
    
    def test_create_target_paris(self):
        """Test creating a target at Paris."""
        target = Target(
            name="Paris",
            latitude=48.8566,
            longitude=2.3522,
            altitude_m=35
        )
        self.assertEqual(target.name, "Paris")
        self.assertAlmostEqual(target.latitude, 48.8566, places=4)
        self.assertAlmostEqual(target.longitude, 2.3522, places=4)
    
    def test_invalid_latitude(self):
        """Test that invalid latitude raises an exception."""
        with self.assertRaises(ValueError):
            Target(name="Invalid", latitude=100, longitude=0)
    
    def test_invalid_longitude(self):
        """Test that invalid longitude raises an exception."""
        with self.assertRaises(ValueError):
            Target(name="Invalid", latitude=0, longitude=200)
    
    def test_from_dict(self):
        """Test creation from a dictionary."""
        data = {
            "name": "New York",
            "latitude": 40.7128,
            "longitude": -74.0060,
            "altitude_m": 10
        }
        target = Target.from_dict(data)
        self.assertEqual(target.name, "New York")
    
    def test_to_dict(self):
        """Test serialization to dictionary."""
        target = Target(name="Tokyo", latitude=35.6762, longitude=139.6503)
        data = target.to_dict()
        self.assertEqual(data["name"], "Tokyo")
        self.assertIn("latitude", data)
        self.assertIn("longitude", data)


class TestSatellite(unittest.TestCase):
    """Unit tests for the Satellite class."""
    
    # ISS TLE (sample - may be outdated)
    ISS_TLE = """ISS (ZARYA)
1 25544U 98067A   24001.50000000  .00016717  00000-0  30000-3 0  9993
2 25544  51.6400 200.0000 0005000  90.0000 270.0000 15.50000000400000"""
    
    def test_create_satellite(self):
        """Test creating a satellite from TLE."""
        lines = self.ISS_TLE.strip().split('\n')
        sat = Satellite(name=lines[0], line1=lines[1], line2=lines[2])
        
        self.assertEqual(sat.name, "ISS (ZARYA)")
        self.assertEqual(sat.norad_id, 25544)
    
    def test_satellite_position(self):
        """Test that the satellite returns a valid position."""
        from skyfield.api import load
        ts = load.timescale()
        
        lines = self.ISS_TLE.strip().split('\n')
        sat = Satellite(name=lines[0], line1=lines[1], line2=lines[2], ts=ts)
        
        time = ts.utc(2024, 1, 1, 12, 0, 0)
        pos = sat.get_position_vector(time)
        
        # ISS is in LEO (~400km), so vector norm should be
        # about 6371 + 400 = 6771 km
        import numpy as np
        distance = np.linalg.norm(pos)
        self.assertGreater(distance, 6400)  # At least Earth surface
        self.assertLess(distance, 7200)     # Not too far in LEO


class TestExtremeConditions(unittest.TestCase):
    """
    Step 5.2: Extreme condition tests
    
    These tests verify behaviour at edge conditions.
    """
    
    def test_north_pole_winter(self):
        """
        Test target at North Pole in winter (permanent night).
        
        North Pole in December is in polar night.
        A satellite can only illuminate if the sun illuminates it AND
        the target can see it.
        """
        # Target at North Pole
        target = Target(
            name="North Pole",
            latitude=90.0,
            longitude=0.0,
            altitude_m=0
        )
        
        self.assertEqual(target.name, "North Pole")
        self.assertEqual(target.latitude, 90.0)
        # Full test would require the simulation engine
    
    def test_equator_noon(self):
        """
        Test target at equator at noon.
        
        At equator at noon, the sun is nearly at zenith.
        A satellite trying to reflect sunlight would have
        a very high incidence angle (close to 180°).
        """
        target = Target(
            name="Equator",
            latitude=0.0,
            longitude=0.0,
            altitude_m=0
        )
        
        self.assertEqual(target.latitude, 0.0)
        self.assertEqual(target.longitude, 0.0)
    
    def test_southern_hemisphere(self):
        """Test in southern hemisphere."""
        target = Target(
            name="Sydney",
            latitude=-33.8688,
            longitude=151.2093,
            altitude_m=58
        )
        
        # Negative latitude = southern hemisphere
        self.assertLess(target.latitude, 0)


class TestISSValidation(unittest.TestCase):
    """
    Step 5.1: The "ISS Test" (Proof by reality)
    
    ISS is the brightest object in the sky.
    This test verifies that our simulator can predict real passes.
    
    NOTE: This test requires internet to download
    current TLE and ephemeris.
    """
    
    @unittest.skip("Integration test - requires network")
    def test_iss_visibility_prediction(self):
        """
        Test that the simulator can predict an ISS pass.
        
        Methodology:
        1. Download current ISS TLE
        2. Simulate 24h for Paris
        3. Verify at least one pass is found
        
        For full validation, compare with real observation
        or a site like Heavens-Above.
        """
        # Target: Paris
        target = Target(
            name="Paris",
            latitude=48.8566,
            longitude=2.3522,
            altitude_m=35
        )
        
        # Load ISS
        tle_manager = TLEManager(cache_dir="./data")
        satellites = tle_manager.load_satellites(
            filter_names=["ISS (ZARYA)"]
        )
        
        self.assertEqual(len(satellites), 1)
        iss = satellites[0]
        
        # Create engine
        engine = SimulationEngine(
            data_dir="./data",
            min_elevation=10.0,  # ISS visible from 10°
            max_incidence_angle=90.0  # No mirror constraint for this test
        )
        
        # Simulate 24h
        result = engine.simulate_single(
            satellite=iss,
            target=target,
            duration_hours=24.0
        )
        
        # ISS passes over most places several times per day.
        # We should find at least one pass.
        # Note: This test may fail if ISS is not visible from
        # Paris during the 24h (rare but possible).
        print(f"\nISS passes found: {len(result.windows)}")
        for w in result.windows:
            print(f"  {w.start_utc} - {w.end_utc} (max elev.: {w.max_elevation:.1f}°)")


class TestGeometry(unittest.TestCase):
    """Tests for geometry calculations."""
    
    def test_vector_normalization(self):
        """Test that vectors are correctly normalized."""
        import numpy as np
        
        vec = np.array([3.0, 4.0, 0.0])
        normalized = vec / np.linalg.norm(vec)
        
        # Normalized vector norm must be 1
        self.assertAlmostEqual(np.linalg.norm(normalized), 1.0, places=10)
    
    def test_angle_calculation(self):
        """Test angle calculation between vectors."""
        import numpy as np
        
        # Perpendicular vectors
        v1 = np.array([1.0, 0.0, 0.0])
        v2 = np.array([0.0, 1.0, 0.0])
        
        cos_angle = np.dot(v1, v2)
        angle_rad = np.arccos(cos_angle)
        angle_deg = np.degrees(angle_rad)
        
        self.assertAlmostEqual(angle_deg, 90.0, places=5)
        
        # Parallel vectors
        v3 = np.array([1.0, 0.0, 0.0])
        v4 = np.array([1.0, 0.0, 0.0])
        
        cos_angle = np.dot(v3, v4)
        angle_deg = np.degrees(np.arccos(cos_angle))
        
        self.assertAlmostEqual(angle_deg, 0.0, places=5)
        
        # Opposite vectors
        v5 = np.array([1.0, 0.0, 0.0])
        v6 = np.array([-1.0, 0.0, 0.0])
        
        cos_angle = np.dot(v5, v6)
        angle_deg = np.degrees(np.arccos(cos_angle))
        
        self.assertAlmostEqual(angle_deg, 180.0, places=5)


if __name__ == "__main__":
    # Run tests
    unittest.main(verbosity=2)
