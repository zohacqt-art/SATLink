"""Sanity checks for the engine: python checks.py"""
import numpy as np
import pandas as pd

import satsim as s

er = s.load_catalog("data/earth_resources.csv")
sar = s.load_catalog("data/sar.csv")
for name in ["TERRA", "AQUA", "LANDSAT 8", "SENTINEL-2A"]:
    r = er[er.OBJECT_NAME == name].iloc[0]
    rate = s.j2_rates(r.SMA_KM, r.ECCENTRICITY, np.radians(r.INCLINATION), r.MEAN_MOTION * 2 * np.pi / 86400)[0]
    print(f"{name:12s} RAAN drift {np.degrees(rate) * 86400:.4f} deg/day (sun-synchronous = 0.9856)")
t = pd.date_range("2026-11-09", periods=24, freq="1h")
for name in ["GOES 18", "GOES 16", "METEOSAT-12 (MTG-I1)", "INSAT-3DR"]:
    r = sar[sar.OBJECT_NAME == name].iloc[0]
    _, lon = s.subpoint(s.eci_to_ecef(s.propagate(r, t), t))
    print(f"{name:22s} longitude {lon.min():8.2f} to {lon.max():8.2f}")
g = 100.0
print("Rayleigh BPSK  numeric", s.average_ber_per(20, "BPSK", 0, 1, 0.0)[0][0],
      " closed form", 0.5 * (1 - np.sqrt(g / (1 + g))))
for mod in ["BPSK", "QPSK", "8PSK", "16QAM"]:
    for k in [None, 10.0]:
        e = [4, 8]
        th = s.average_ber_per(e, mod, 0, 1, k)[0]
        mc = s.monte_carlo_ber(e, mod, k, 400_000)
        print(f"{mod:6s} K={k}: theory {th.round(5)}  monte-carlo {mc.round(5)}")
