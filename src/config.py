"""
config.py
Central configuration for the Construction Site Safety & Cost Visualizer.
Course : Data Visualization Lab (ADS 0613-216), Fall 2026
Student: Roll 251035037  |  Project 14
"""
from pathlib import Path

# ----------------------------------------------------------------------
# Reproducibility: the roll number is used as the random seed so that the
# synthetic dataset is unique to this student and fully reproducible.
# ----------------------------------------------------------------------
ROLL_NUMBER = 251035037
SEED = ROLL_NUMBER

# ----------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
FIGURES_DIR = BASE_DIR / "figures"
SCREENSHOTS_DIR = BASE_DIR / "screenshots"
REPORT_DIR = BASE_DIR / "report"

# ----------------------------------------------------------------------
# Project timeline
# ----------------------------------------------------------------------
SITE_NAME = "GUB Tower Construction Site"
PROJECT_START = "2026-01-01"
PROJECT_DAYS = 180
SENSOR_INTERVAL_MIN = 60          # one sensor reading per zone per hour

# ----------------------------------------------------------------------
# Site layout: 100 m x 80 m, split into 6 zones (2D bounding boxes, metres)
# base_risk = inherent hazard level of the zone (0-1 scale)
# ----------------------------------------------------------------------
SITE_WIDTH_M = 100
SITE_LENGTH_M = 80

ZONES = {
    "Z1-Excavation":     {"x0": 0,  "y0": 0,  "x1": 35,  "y1": 40, "base_risk": 0.70},
    "Z2-Foundation":     {"x0": 35, "y0": 0,  "x1": 70,  "y1": 40, "base_risk": 0.50},
    "Z3-Crane-Lifting":  {"x0": 70, "y0": 0,  "x1": 100, "y1": 40, "base_risk": 0.85},
    "Z4-Scaffolding":    {"x0": 0,  "y0": 40, "x1": 35,  "y1": 80, "base_risk": 0.75},
    "Z5-Material-Store": {"x0": 35, "y0": 40, "x1": 70,  "y1": 80, "base_risk": 0.30},
    "Z6-Electrical":     {"x0": 70, "y0": 40, "x1": 100, "y1": 80, "base_risk": 0.60},
}

# ----------------------------------------------------------------------
# Contractors (reliability affects delays / cost overrun / incidents)
# ----------------------------------------------------------------------
CONTRACTORS = {
    "BuildRight Ltd":   {"efficiency": 0.95, "safety_culture": 0.90},
    "Padma Builders":   {"efficiency": 0.85, "safety_culture": 0.75},
    "Meghna Infra":     {"efficiency": 0.75, "safety_culture": 0.65},
    "Jamuna Const.":    {"efficiency": 0.90, "safety_culture": 0.80},
}

# ----------------------------------------------------------------------
# Equipment fleet
# ----------------------------------------------------------------------
EQUIPMENT = [
    "Tower Crane", "Excavator", "Concrete Mixer", "Bulldozer",
    "Forklift", "Generator", "Scaffold Lift", "Dump Truck",
]

# ----------------------------------------------------------------------
# Project milestones: (name, planned_start_day, planned_duration_days)
# ----------------------------------------------------------------------
MILESTONES = [
    ("Site Clearing",         0,   12),
    ("Excavation",            10,  25),
    ("Foundation Work",       32,  30),
    ("Column & Beam Casting", 58,  35),
    ("Scaffolding Setup",     80,  20),
    ("Slab Casting",          95,  30),
    ("Electrical Conduit",    120, 25),
    ("Brickwork & Finishing", 140, 38),
]

# ----------------------------------------------------------------------
# Safety thresholds (used in cleaning + dashboard alerts)
# ----------------------------------------------------------------------
NOISE_DB_LIMIT = 85
DUST_PM25_LIMIT = 150
VIBRATION_LIMIT = 6.0
HAZARD_ALERT_THRESHOLD = 0.70


def ensure_dirs() -> None:
    """Create all output folders if they do not exist."""
    for folder in (RAW_DIR, PROCESSED_DIR, FIGURES_DIR, SCREENSHOTS_DIR, REPORT_DIR):
        folder.mkdir(parents=True, exist_ok=True)