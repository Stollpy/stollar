#!/usr/bin/env python3
"""
Stollar - Satellite Mirror Reflection Simulator

Main entry point for the simulator.
Usage: python -m src.main --config config.json
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional

try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False

from .target import Target
from .satellite import Satellite, TLEManager
from .engine import SimulationEngine, SimulationResult


def load_config(config_path: str) -> dict:
    """Load configuration from a JSON file."""
    with open(config_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_targets(config: dict) -> List[Target]:
    """Create Target objects from configuration."""
    targets = []
    for t in config.get("targets", []):
        target = Target.from_dict(t)
        targets.append(target)
    return targets


def load_satellites(config: dict) -> List[Satellite]:
    """Load satellites according to configuration."""
    sat_config = config.get("satellites", {})
    data_config = config.get("data", {})
    
    tle_manager = TLEManager(
        cache_dir=data_config.get("data_dir", "./data"),
        cache_hours=sat_config.get("cache_hours", 24)
    )
    
    source = sat_config.get("source", "celestrak")
    
    if source == "celestrak":
        url = sat_config.get("url")
        filter_names = sat_config.get("filter")
        return tle_manager.load_satellites(url=url, filter_names=filter_names)
    
    elif source == "manual":
        # Manual TLE provided in config
        satellites = []
        for tle_data in sat_config.get("tle_list", []):
            sat = tle_manager.load_from_lines(
                name=tle_data["name"],
                line1=tle_data["line1"],
                line2=tle_data["line2"]
            )
            satellites.append(sat)
        return satellites
    
    else:
        raise ValueError(f"Unknown TLE source: {source}")


def create_engine(config: dict) -> SimulationEngine:
    """Create the simulation engine from configuration."""
    sim_config = config.get("simulation", {})
    data_config = config.get("data", {})
    
    return SimulationEngine(
        data_dir=data_config.get("data_dir", "./data"),
        ephemeris_file=data_config.get("ephemeris", "de421.bsp"),
        min_elevation=sim_config.get("min_elevation_degrees", 15.0),
        max_incidence_angle=sim_config.get("max_incidence_angle_degrees", 60.0),
        coarse_step=sim_config.get("coarse_step_seconds", 60),
        fine_step=sim_config.get("fine_step_seconds", 1)
    )


def parse_start_time(config: dict) -> Optional[datetime]:
    """Parse simulation start time."""
    sim_config = config.get("simulation", {})
    start = sim_config.get("start_time", "auto")
    
    if start == "auto" or start is None:
        return None  # Use current time
    
    return datetime.fromisoformat(start.replace("Z", ""))


def print_results_rich(result: SimulationResult, console: Console):
    """Display results with Rich (advanced formatting)."""
    console.print()
    console.print(Panel.fit(
        f"[bold green]Stollar simulation completed[/bold green]\n"
        f"Period: {result.simulation_start.strftime('%Y-%m-%d %H:%M')} → "
        f"{result.simulation_end.strftime('%Y-%m-%d %H:%M')} UTC",
        title="Results"
    ))
    
    if not result.windows:
        console.print("\n[yellow]No reflection window found.[/yellow]")
        return
    
    table = Table(title=f"{len(result.windows)} Reflection Window(s)")
    table.add_column("Satellite", style="cyan")
    table.add_column("Target", style="green")
    table.add_column("Start (UTC)", style="white")
    table.add_column("End (UTC)", style="white")
    table.add_column("Duration", style="yellow")
    table.add_column("Max Elev.", style="magenta")
    table.add_column("Mirror Angle", style="blue")
    
    for w in result.windows:
        duration = f"{w.duration_seconds:.0f}s"
        if w.duration_seconds >= 60:
            duration = f"{w.duration_seconds/60:.1f}min"
        
        table.add_row(
            w.satellite_name[:20],
            w.target_name,
            w.start_utc.strftime("%H:%M:%S"),
            w.end_utc.strftime("%H:%M:%S"),
            duration,
            f"{w.max_elevation:.1f}°",
            f"{w.min_incidence_angle/2:.1f}°"
        )
    
    console.print(table)


def print_results_simple(result: SimulationResult):
    """Display results in plain text mode."""
    print()
    print("=" * 60)
    print("STOLLAR SIMULATION RESULTS")
    print("=" * 60)
    print(f"Period: {result.simulation_start.isoformat()}Z → {result.simulation_end.isoformat()}Z")
    print(f"Satellites: {', '.join(result.satellites)}")
    print(f"Targets: {', '.join(result.targets)}")
    print()
    
    if not result.windows:
        print("No reflection window found.")
        return
    
    print(f"{len(result.windows)} REFLECTION WINDOW(S):")
    print("-" * 60)
    
    for i, w in enumerate(result.windows, 1):
        print(f"\n[{i}] {w.satellite_name} → {w.target_name}")
        print(f"    Start:    {w.start_utc.strftime('%Y-%m-%d %H:%M:%S')} UTC")
        print(f"    End:      {w.end_utc.strftime('%Y-%m-%d %H:%M:%S')} UTC")
        print(f"    Duration: {w.duration_seconds:.0f} seconds")
        print(f"    Max elev.: {w.max_elevation:.1f}°")
        print(f"    Optimal mirror angle: {w.min_incidence_angle/2:.1f}°")


def save_results(result: SimulationResult, output_config: dict):
    """Save results to a file."""
    output_file = output_config.get("file", "results.json")
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(result.to_json(indent=2))
    
    print(f"\n[Output] Results saved to: {output_file}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Stollar - Solar reflection simulator via space mirror",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m src.main --config config.json
  python -m src.main --config config.json --output results.json
  python -m src.main --config config.json --duration 48
        """
    )
    parser.add_argument(
        "--config", "-c",
        default="config.json",
        help="JSON configuration file (default: config.json)"
    )
    parser.add_argument(
        "--output", "-o",
        help="Output file (overrides config)"
    )
    parser.add_argument(
        "--duration", "-d",
        type=float,
        help="Simulation duration in hours (overrides config)"
    )
    parser.add_argument(
        "--no-console",
        action="store_true",
        help="Disable console output"
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Force TLE re-download"
    )
    
    args = parser.parse_args()
    
    # Load configuration
    print(f"[Config] Loading {args.config}")
    try:
        config = load_config(args.config)
    except FileNotFoundError:
        print(f"[Error] Configuration file not found: {args.config}")
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"[Error] Invalid JSON configuration: {e}")
        sys.exit(1)
    
    # Apply CLI arguments to config
    if args.output:
        config.setdefault("output", {})["file"] = args.output
    if args.duration:
        config.setdefault("simulation", {})["duration_hours"] = args.duration
    
    # Load components
    print("\n[Init] Loading components...")
    
    targets = load_targets(config)
    if not targets:
        print("[Error] No target defined in configuration")
        sys.exit(1)
    print(f"[Init] {len(targets)} target(s) loaded")
    
    try:
        satellites = load_satellites(config)
    except Exception as e:
        print(f"[Error] Failed to load satellites: {e}")
        sys.exit(1)
    
    if not satellites:
        print("[Error] No satellite found")
        sys.exit(1)
    print(f"[Init] {len(satellites)} satellite(s) loaded")
    
    engine = create_engine(config)
    
    # Run simulation
    start_time = parse_start_time(config)
    duration = config.get("simulation", {}).get("duration_hours", 24.0)
    
    result = engine.simulate(
        satellites=satellites,
        targets=targets,
        start=start_time,
        duration_hours=duration
    )
    
    # Display results
    output_config = config.get("output", {})
    
    if not args.no_console and output_config.get("console", True):
        if RICH_AVAILABLE:
            console = Console()
            print_results_rich(result, console)
        else:
            print_results_simple(result)
    
    # Save results
    if output_config.get("file"):
        save_results(result, output_config)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
