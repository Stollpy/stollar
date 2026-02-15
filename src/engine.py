"""
SimulationEngine - Orchestrates all reflection calculations.

Responsibilities:
- Manage clock (UTC)
- Load ephemeris (Sun position)
- Orchestrate reflection calculations
- Two-pass algorithm (coarse then fine)
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Iterator
from datetime import datetime, timedelta
from pathlib import Path
import json
import numpy as np
from skyfield.api import load, Loader
from skyfield.timelib import Time

from .target import Target
from .satellite import Satellite, TLEManager


@dataclass
class ReflectionWindow:
    """
    Represents a time window when reflection is possible.
    
    Attributes:
        satellite_name: Satellite name
        target_name: Target name
        start_utc: Window start (UTC)
        end_utc: Window end (UTC)
        max_elevation: Maximum elevation reached (degrees)
        min_incidence_angle: Minimum incidence angle (best angle)
        samples: Detailed samples during the window
    """
    satellite_name: str
    target_name: str
    start_utc: datetime
    end_utc: datetime
    max_elevation: float = 0.0
    min_incidence_angle: float = 180.0
    samples: List[Dict] = field(default_factory=list)
    
    @property
    def duration_seconds(self) -> float:
        """Window duration in seconds."""
        return (self.end_utc - self.start_utc).total_seconds()
    
    def to_dict(self) -> dict:
        """Serialize window to JSON dictionary."""
        return {
            "satellite": self.satellite_name,
            "target": self.target_name,
            "start_utc": self.start_utc.isoformat() + "Z",
            "end_utc": self.end_utc.isoformat() + "Z",
            "duration_sec": self.duration_seconds,
            "max_elevation": round(self.max_elevation, 2),
            "best_incidence_angle": round(self.min_incidence_angle, 2)
        }


@dataclass
class SimulationResult:
    """
    Complete result of a simulation.
    """
    simulation_start: datetime
    simulation_end: datetime
    targets: List[str]
    satellites: List[str]
    windows: List[ReflectionWindow]
    config: dict
    
    def to_dict(self) -> dict:
        """Serialize the full result."""
        return {
            "simulation": {
                "start_utc": self.simulation_start.isoformat() + "Z",
                "end_utc": self.simulation_end.isoformat() + "Z",
                "duration_hours": (self.simulation_end - self.simulation_start).total_seconds() / 3600
            },
            "targets": self.targets,
            "satellites": self.satellites,
            "windows_count": len(self.windows),
            "windows": [w.to_dict() for w in self.windows],
            "config": self.config
        }
    
    def to_json(self, indent: int = 2) -> str:
        """Export as formatted JSON."""
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)


class SimulationEngine:
    """
    Simulation engine for computing solar reflection windows.
    
    Two-pass algorithm:
    1. Coarse pass (60s): Fast scan to identify potential windows
    2. Fine pass (1s): Refinement to find exact boundaries
    """
    
    def __init__(self, 
                 data_dir: str = "./data",
                 ephemeris_file: str = "de421.bsp",
                 min_elevation: float = 15.0,
                 max_incidence_angle: float = 60.0,
                 coarse_step: int = 60,
                 fine_step: int = 1):
        """
        Initialize the simulation engine.
        
        Args:
            data_dir: Directory for data (ephemeris)
            ephemeris_file: Ephemeris file to use
            min_elevation: Minimum elevation in degrees (atmospheric mask)
            max_incidence_angle: Maximum mirror incidence angle (dead zone)
            coarse_step: Coarse step in seconds (pass 1)
            fine_step: Fine step in seconds (pass 2)
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        self.min_elevation = min_elevation
        self.max_incidence_angle = max_incidence_angle
        self.coarse_step = coarse_step
        self.fine_step = fine_step
        
        # Load Skyfield with data directory
        self.loader = Loader(str(self.data_dir))
        self.ts = self.loader.timescale()
        
        # Load ephemeris
        print(f"[Engine] Loading ephemeris ({ephemeris_file})...")
        self.ephemeris = self.loader(ephemeris_file)
        self.earth = self.ephemeris['earth']
        self.sun = self.ephemeris['sun']
        print(f"[Engine] Ephemeris loaded")
    
    def _get_sun_position(self, time: Time):
        """Compute Sun position in GCRS frame."""
        return self.earth.at(time).observe(self.sun).apparent()
    
    def _calculate_reflection_geometry(self, 
                                       satellite: Satellite, 
                                       target: Target, 
                                       time: Time) -> Optional[Dict]:
        """
        Compute reflection geometry for a given instant.
        
        Returns:
            Dict with geometric parameters if reflection possible, None otherwise
        """
        # 1. Check if satellite is in sunlight
        if not satellite.is_sunlit(self.ephemeris, time):
            return None  # Satellite in shadow - STOP
        
        # 2. Compute satellite elevation as seen from target
        sat_pos = satellite.get_position_gcrs(time)
        elevation, azimuth, distance = target.observe(sat_pos, time)
        
        if elevation < self.min_elevation:
            return None  # Satellite too low or below horizon - STOP
        
        # 3. Compute vectors for reflection geometry
        sat_vec = satellite.get_position_vector(time)
        target_vec = target.get_position_vector(time)
        
        # Sun position
        sun_pos = self._get_sun_position(time)
        sun_vec = np.array(sun_pos.position.km)
        
        # Sun -> Satellite vector
        sun_to_sat = sat_vec - sun_vec
        sun_to_sat_normalized = sun_to_sat / np.linalg.norm(sun_to_sat)
        
        # Satellite -> Target vector
        sat_to_target = target_vec - sat_vec
        sat_to_target_normalized = sat_to_target / np.linalg.norm(sat_to_target)
        
        # 4. Compute incidence angle (between incident and reflected rays)
        cos_angle = np.dot(-sun_to_sat_normalized, sat_to_target_normalized)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)  # Avoid numerical errors
        incidence_angle = np.degrees(np.arccos(cos_angle))
        
        # Mirror angle is half the incidence angle
        mirror_angle = incidence_angle / 2
        
        # 5. Check maximum angle constraint (dead zone)
        if mirror_angle > self.max_incidence_angle:
            return None  # Angle too large - STOP
        
        # 6. Compute mirror normal direction (bisector)
        incident = -sun_to_sat_normalized  # Direction toward Sun
        reflected = sat_to_target_normalized  # Direction toward target
        mirror_normal = (incident + reflected)
        mirror_normal = mirror_normal / np.linalg.norm(mirror_normal)
        
        return {
            "time_utc": time.utc_datetime(),
            "elevation": elevation,
            "azimuth": azimuth,
            "distance_km": distance,
            "incidence_angle": incidence_angle,
            "mirror_angle": mirror_angle,
            "mirror_normal": mirror_normal.tolist(),
            "satellite_altitude_km": satellite.get_altitude_km(time)
        }
    
    def _generate_time_range(self, start: datetime, end: datetime, step_seconds: int) -> Iterator[Time]:
        """Generate a series of instants between start and end."""
        current = start
        while current <= end:
            yield self.ts.utc(current.year, current.month, current.day,
                             current.hour, current.minute, current.second)
            current += timedelta(seconds=step_seconds)
    
    def _find_windows_coarse(self, 
                             satellite: Satellite, 
                             target: Target,
                             start: datetime, 
                             end: datetime) -> List[Tuple[datetime, datetime]]:
        """
        Pass 1: Coarse scan to find potential windows.
        
        Returns:
            List of (start, end) tuples for detected windows
        """
        windows = []
        window_start = None
        last_valid_time = None
        
        for time in self._generate_time_range(start, end, self.coarse_step):
            result = self._calculate_reflection_geometry(satellite, target, time)
            current_time = time.utc_datetime()
            
            if result is not None:
                # Reflection possible
                if window_start is None:
                    window_start = current_time
                last_valid_time = current_time
            else:
                # Reflection impossible
                if window_start is not None:
                    # Close previous window
                    windows.append((window_start, last_valid_time))
                    window_start = None
                    last_valid_time = None
        
        # Close any window still open at the end
        if window_start is not None and last_valid_time is not None:
            windows.append((window_start, last_valid_time))
        
        return windows
    
    def _refine_window(self, 
                       satellite: Satellite, 
                       target: Target,
                       coarse_start: datetime, 
                       coarse_end: datetime) -> ReflectionWindow:
        """
        Pass 2: Refine a window to find exact boundaries.
        
        Returns:
            ReflectionWindow with precise boundaries and statistics
        """
        # Slightly extend search to find true boundaries
        search_start = coarse_start - timedelta(seconds=self.coarse_step)
        search_end = coarse_end + timedelta(seconds=self.coarse_step)
        
        window_start = None
        window_end = None
        max_elevation = 0.0
        min_incidence = 180.0
        samples = []
        
        for time in self._generate_time_range(search_start, search_end, self.fine_step):
            result = self._calculate_reflection_geometry(satellite, target, time)
            current_time = time.utc_datetime()
            
            if result is not None:
                if window_start is None:
                    window_start = current_time
                window_end = current_time
                
                # Update statistics
                max_elevation = max(max_elevation, result["elevation"])
                min_incidence = min(min_incidence, result["incidence_angle"])
                
                # Keep a few samples (not all to save memory)
                if len(samples) < 10 or result["elevation"] >= max_elevation * 0.95:
                    samples.append(result)
        
        return ReflectionWindow(
            satellite_name=satellite.name,
            target_name=target.name,
            start_utc=window_start or coarse_start,
            end_utc=window_end or coarse_end,
            max_elevation=max_elevation,
            min_incidence_angle=min_incidence,
            samples=samples
        )
    
    def simulate(self, 
                 satellites: List[Satellite], 
                 targets: List[Target],
                 start: datetime = None, 
                 duration_hours: float = 24.0) -> SimulationResult:
        """
        Run the full simulation.
        
        Args:
            satellites: List of satellites to simulate
            targets: List of ground targets
            start: Simulation start (default: now)
            duration_hours: Simulation duration in hours
            
        Returns:
            SimulationResult containing all found windows
        """
        start = start or datetime.utcnow()
        end = start + timedelta(hours=duration_hours)
        
        print(f"\n[Simulation] Starting")
        print(f"  Period: {start.isoformat()}Z → {end.isoformat()}Z ({duration_hours}h)")
        print(f"  Satellites: {len(satellites)}")
        print(f"  Targets: {len(targets)}")
        print(f"  Parameters: min elevation={self.min_elevation}°, max angle={self.max_incidence_angle}°")
        
        all_windows = []
        
        # Double loop: N satellites × M targets
        for sat in satellites:
            print(f"\n[Satellite] {sat.name} (NORAD {sat.norad_id})")
            
            if not sat.is_tle_fresh(max_age_days=7):
                print(f"  ⚠️  TLE outdated (epoch: {sat.epoch.isoformat()})")
            
            for target in targets:
                print(f"  → Target: {target.name}")
                
                # Pass 1: Coarse scan
                coarse_windows = self._find_windows_coarse(sat, target, start, end)
                print(f"    Pass 1: {len(coarse_windows)} window(s) detected")
                
                # Pass 2: Refinement
                for coarse_start, coarse_end in coarse_windows:
                    window = self._refine_window(sat, target, coarse_start, coarse_end)
                    all_windows.append(window)
                    print(f"    ✓ {window.start_utc.strftime('%H:%M:%S')} → "
                          f"{window.end_utc.strftime('%H:%M:%S')} "
                          f"({window.duration_seconds:.0f}s, max elev. {window.max_elevation:.1f}°)")
        
        # Sort windows by start time
        all_windows.sort(key=lambda w: w.start_utc)
        
        config = {
            "min_elevation": self.min_elevation,
            "max_incidence_angle": self.max_incidence_angle,
            "coarse_step": self.coarse_step,
            "fine_step": self.fine_step
        }
        
        result = SimulationResult(
            simulation_start=start,
            simulation_end=end,
            targets=[t.name for t in targets],
            satellites=[s.name for s in satellites],
            windows=all_windows,
            config=config
        )
        
        print(f"\n[Simulation] Completed - {len(all_windows)} reflection window(s) found")
        
        return result
    
    def simulate_single(self, 
                        satellite: Satellite, 
                        target: Target,
                        start: datetime = None, 
                        duration_hours: float = 24.0) -> SimulationResult:
        """Shortcut to simulate a single satellite/target pair."""
        return self.simulate([satellite], [target], start, duration_hours)
