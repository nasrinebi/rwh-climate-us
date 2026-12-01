"""RASP: Rainwater Analysis and Simulation Program (Python).

rasp.model   corrected model (RASP v2) used for all new analyses
rasp.legacy  line-by-line translation of the 2017 MATLAB Rain.m, kept only
             for regression testing against the original program
"""
from .model import (RULES, TankResult, indoor_demand_hourly,
                    irrigation_rasp2018_hourly, rasp2018_demand_hourly,
                    roof_inflow, run_tank, simulate_batch, simulate_series)

__version__ = "2.0.0"
