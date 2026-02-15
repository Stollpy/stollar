"""
Target - Represents a ground client that wants to receive reflected sunlight.

Responsibilities:
- Store target geographic coordinates
- Compute its vector position (GCRS) at time T
- Provide elevation and azimuth for an observed object
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
from skyfield.api import wgs84, load
from skyfield.toposlib import GeographicPosition
from skyfield.positionlib import ICRF


@dataclass
class Target:
    """
    Represents a ground target (house, building, city).
    
    Attributes:
        name: Target identifier (e.g. "Paris", "House")
        latitude: Latitude in decimal degrees (-90 to +90)
        longitude: Longitude in decimal degrees (-180 to +180)
        altitude_m: Altitude above sea level in meters (default: 0)
    """
    name: str
    latitude: float
    longitude: float
    altitude_m: float = 0.0
    
    def __post_init__(self):
        """Validate coordinates."""
        if not -90 <= self.latitude <= 90:
            raise ValueError(f"Invalid latitude: {self.latitude}. Must be between -90 and +90.")
        if not -180 <= self.longitude <= 180:
            raise ValueError(f"Invalid longitude: {self.longitude}. Must be between -180 and +180.")
        if self.altitude_m < -500:  # Dead Sea ~-430m
            raise ValueError(f"Invalid altitude: {self.altitude_m}m. Value too low.")
        
        # Create Skyfield geographic object
        self._geographic: GeographicPosition = wgs84.latlon(
            self.latitude, 
            self.longitude, 
            elevation_m=self.altitude_m
        )
    
    @property
    def geographic(self) -> GeographicPosition:
        """Return Skyfield GeographicPosition object."""
        return self._geographic
    
    def get_position_gcrs(self, time) -> ICRF:
        """
        Compute target position in GCRS (Geocentric Celestial Reference System)
        at a given time.
        
        Args:
            time: Skyfield Time object for the computation instant
            
        Returns:
            Target ICRF position
        """
        return self._geographic.at(time)
    
    def get_position_vector(self, time) -> np.ndarray:
        """
        Return position vector (X, Y, Z) in kilometers in GCRS frame.
        
        Args:
            time: Skyfield Time object
            
        Returns:
            np.ndarray of shape (3,) containing [X, Y, Z] in km
        """
        position = self.get_position_gcrs(time)
        return np.array(position.position.km)
    
    def observe(self, satellite_position: ICRF, time) -> Tuple[float, float, float]:
        """
        Compute elevation, azimuth and distance of an object as seen from the target.
        
        Args:
            satellite_position: Satellite ICRF position
            time: Skyfield Time object
            
        Returns:
            Tuple (elevation_degrees, azimuth_degrees, distance_km)
        """
        # Target position
        target_pos = self.get_position_gcrs(time)
        
        # Vector from target to satellite (difference)
        difference = satellite_position - target_pos
        
        # Convert to topocentric coordinates (alt/az)
        topocentric = difference.altaz()
        
        elevation = topocentric[0].degrees  # Altitude (elevation)
        azimuth = topocentric[1].degrees    # Azimuth
        distance = topocentric[2].km        # Distance
        
        return elevation, azimuth, distance
    
    def is_night(self, sun_position: ICRF, time) -> bool:
        """
        Check if it is night at the target location.
        
        Night is defined as sun below horizon (elevation < 0°).
        Civil twilight < -6°, nautical < -12°, astronomical < -18°.
        
        Args:
            sun_position: Sun ICRF position
            time: Skyfield Time object
            
        Returns:
            True if sun is below horizon (night)
        """
        elevation, _, _ = self.observe(sun_position, time)
        return elevation < 0
    
    def __repr__(self) -> str:
        return f"Target(name='{self.name}', lat={self.latitude:.4f}, lon={self.longitude:.4f}, alt={self.altitude_m}m)"
    
    def to_dict(self) -> dict:
        """Serialize target to dictionary."""
        return {
            "name": self.name,
            "latitude": self.latitude,
            "longitude": self.longitude,
            "altitude_m": self.altitude_m
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> "Target":
        """Create a Target from a dictionary."""
        return cls(
            name=data["name"],
            latitude=data["latitude"],
            longitude=data["longitude"],
            altitude_m=data.get("altitude_m", 0.0)
        )
