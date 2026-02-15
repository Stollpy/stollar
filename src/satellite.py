"""
Satellite (Space Mirror) - Represents an orbiting satellite equipped with a mirror.

Responsibilities:
- Store orbital parameters (TLE - Two-Line Elements)
- Compute position (X, Y, Z) at time T
- Check if it is sunlit or in Earth's shadow
"""

from dataclasses import dataclass, field
from typing import Optional, List, Tuple
from pathlib import Path
from datetime import datetime, timedelta
import os
import numpy as np
import requests
from skyfield.api import load, EarthSatellite
from skyfield.positionlib import ICRF


@dataclass
class Satellite:
    """
    Represents an orbiting satellite with its TLE parameters.
    
    Attributes:
        name: Satellite name (TLE line 0)
        line1: TLE line 1
        line2: TLE line 2
        ts: Skyfield timescale for time conversions
    """
    name: str
    line1: str
    line2: str
    ts: object = field(default=None, repr=False)
    _earth_satellite: EarthSatellite = field(default=None, init=False, repr=False)
    
    def __post_init__(self):
        """Initialize Skyfield EarthSatellite object."""
        if self.ts is None:
            self.ts = load.timescale()
        
        # Create Skyfield satellite object
        self._earth_satellite = EarthSatellite(self.line1, self.line2, self.name, self.ts)
    
    @property
    def earth_satellite(self) -> EarthSatellite:
        """Return Skyfield EarthSatellite object."""
        return self._earth_satellite
    
    @property
    def epoch(self) -> datetime:
        """Return TLE epoch (validity date)."""
        return self._earth_satellite.epoch.utc_datetime()
    
    @property
    def norad_id(self) -> int:
        """Return satellite NORAD ID."""
        return int(self.line1[2:7])
    
    def get_position_gcrs(self, time) -> ICRF:
        """
        Compute satellite position in GCRS frame at a given time.
        
        Args:
            time: Skyfield Time object
            
        Returns:
            Satellite ICRF position
        """
        return self._earth_satellite.at(time)
    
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
    
    def get_velocity_vector(self, time) -> np.ndarray:
        """
        Return velocity vector (Vx, Vy, Vz) in km/s.
        
        Args:
            time: Skyfield Time object
            
        Returns:
            np.ndarray of shape (3,) containing [Vx, Vy, Vz] in km/s
        """
        position = self.get_position_gcrs(time)
        return np.array(position.velocity.km_per_s)
    
    def is_sunlit(self, ephemeris, time) -> bool:
        """
        Check if the satellite is sunlit (not in Earth's shadow).
        
        Uses simplified cylindrical shadow model.
        
        Args:
            ephemeris: Loaded ephemeris (containing 'earth' and 'sun')
            time: Skyfield Time object
            
        Returns:
            True if satellite is in sunlight, False if in shadow
        """
        return self._earth_satellite.at(time).is_sunlit(ephemeris)
    
    def get_altitude_km(self, time) -> float:
        """
        Compute satellite altitude above Earth's surface.
        
        Args:
            time: Skyfield Time object
            
        Returns:
            Altitude in kilometers
        """
        position = self.get_position_gcrs(time)
        # Distance from Earth center
        distance_from_center = np.linalg.norm(position.position.km)
        # Mean Earth radius
        earth_radius = 6371.0  # km
        return distance_from_center - earth_radius
    
    def is_tle_fresh(self, max_age_days: float = 3.0) -> bool:
        """
        Check if TLE is still fresh (not too old).
        
        In low orbit, TLEs expire quickly due to atmospheric drag.
        
        Args:
            max_age_days: Maximum acceptable age in days
            
        Returns:
            True if TLE is fresh
        """
        age = datetime.utcnow() - self.epoch
        return age.total_seconds() < (max_age_days * 24 * 3600)
    
    def __repr__(self) -> str:
        return f"Satellite(name='{self.name}', norad_id={self.norad_id})"
    
    def to_dict(self) -> dict:
        """Serialize satellite to dictionary."""
        return {
            "name": self.name,
            "line1": self.line1,
            "line2": self.line2,
            "norad_id": self.norad_id,
            "epoch": self.epoch.isoformat()
        }


class TLEManager:
    """
    TLE manager with automatic download and cache.
    
    Handles download from CelesTrak and local cache.
    """
    
    DEFAULT_URL = "https://celestrak.org/NORAD/elements/gp.php?GROUP=stations&FORMAT=tle"
    
    def __init__(self, cache_dir: str = "./data", cache_hours: int = 24):
        """
        Initialize TLE manager.
        
        Args:
            cache_dir: Cache directory for TLE files
            cache_hours: Cache validity duration in hours
        """
        self.cache_dir = Path(cache_dir)
        self.cache_hours = cache_hours
        self.cache_file = self.cache_dir / "tle_cache.txt"
        self.cache_meta = self.cache_dir / "tle_cache_meta.txt"
        self.ts = load.timescale()
        
        # Create cache directory if needed
        self.cache_dir.mkdir(parents=True, exist_ok=True)
    
    def _is_cache_valid(self) -> bool:
        """Check if cache is still valid."""
        if not self.cache_file.exists() or not self.cache_meta.exists():
            return False
        
        try:
            with open(self.cache_meta, 'r') as f:
                timestamp = datetime.fromisoformat(f.read().strip())
            age = datetime.utcnow() - timestamp
            return age.total_seconds() < (self.cache_hours * 3600)
        except Exception:
            return False
    
    def _save_cache(self, content: str) -> None:
        """Save TLE content to cache."""
        with open(self.cache_file, 'w') as f:
            f.write(content)
        with open(self.cache_meta, 'w') as f:
            f.write(datetime.utcnow().isoformat())
    
    def _load_cache(self) -> str:
        """Load TLE content from cache."""
        with open(self.cache_file, 'r') as f:
            return f.read()
    
    def download_tle(self, url: str = None, force: bool = False) -> str:
        """
        Download TLE from CelesTrak (or use cache).
        
        Args:
            url: Download URL (default: CelesTrak stations)
            force: Force download even if cache is valid
            
        Returns:
            Raw TLE content
        """
        url = url or self.DEFAULT_URL
        
        # Check cache
        if not force and self._is_cache_valid():
            print(f"[TLE] Using cache (< {self.cache_hours}h)")
            return self._load_cache()
        
        # Download
        print(f"[TLE] Downloading from {url[:50]}...")
        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            content = response.text
            self._save_cache(content)
            print(f"[TLE] Downloaded and cached")
            return content
        except requests.RequestException as e:
            # Fallback to cache if it exists
            if self.cache_file.exists():
                print(f"[TLE] Download error, using stale cache: {e}")
                return self._load_cache()
            raise RuntimeError(f"Failed to download TLE and no cache: {e}")
    
    def parse_tle(self, content: str, filter_names: List[str] = None) -> List[Satellite]:
        """
        Parse TLE content and create Satellite objects.
        
        Args:
            content: Raw TLE content (3-line format)
            filter_names: Names to filter (None = all)
            
        Returns:
            List of Satellite objects
        """
        satellites = []
        lines = [line.strip() for line in content.strip().split('\n') if line.strip()]
        
        i = 0
        while i < len(lines) - 2:
            # TLE format: Name, Line1, Line2
            name = lines[i]
            line1 = lines[i + 1]
            line2 = lines[i + 2]
            
            # Verify it's a valid TLE
            if line1.startswith('1 ') and line2.startswith('2 '):
                # Apply filter if requested
                if filter_names is None or name in filter_names:
                    try:
                        sat = Satellite(name=name, line1=line1, line2=line2, ts=self.ts)
                        satellites.append(sat)
                    except Exception as e:
                        print(f"[TLE] Parse error for '{name}': {e}")
                i += 3
            else:
                i += 1
        
        print(f"[TLE] {len(satellites)} satellite(s) loaded")
        return satellites
    
    def load_satellites(self, url: str = None, filter_names: List[str] = None, 
                       force_download: bool = False) -> List[Satellite]:
        """
        Download and parse TLE in one operation.
        
        Args:
            url: Download URL
            filter_names: Satellite names to keep
            force_download: Force download
            
        Returns:
            List of Satellite objects
        """
        content = self.download_tle(url, force=force_download)
        return self.parse_tle(content, filter_names)
    
    def load_from_string(self, tle_string: str) -> Satellite:
        """
        Create a satellite from raw TLE string (3 lines).
        
        Args:
            tle_string: TLE in 3 lines (name, line1, line2)
            
        Returns:
            Satellite object
        """
        lines = [line.strip() for line in tle_string.strip().split('\n')]
        if len(lines) != 3:
            raise ValueError("TLE must contain exactly 3 lines")
        
        return Satellite(name=lines[0], line1=lines[1], line2=lines[2], ts=self.ts)
    
    def load_from_lines(self, name: str, line1: str, line2: str) -> Satellite:
        """
        Create a satellite from individual TLE lines.
        
        Args:
            name: Satellite name
            line1: TLE line 1
            line2: TLE line 2
            
        Returns:
            Satellite object
        """
        return Satellite(name=name, line1=line1, line2=line2, ts=self.ts)
