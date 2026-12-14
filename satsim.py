"""Satellite link simulation engine: orbit -> geometry -> link budget -> metrics.

Orbit model: two-body Kepler motion plus J2 secular drift, using the mean
elements in CelesTrak OMM/CSV files. This is NOT SGP4; validate against GMAT.
"""
import numpy as np
import pandas as pd
from scipy.special import erfc
from scipy.stats import ncx2

MU = 398600.4418            # km^3/s^2
RE = 6378.137               # km
J2 = 1.08262668e-3
F = 1 / 298.257223563       # WGS-84 flattening
OMEGA_E = 7.2921158553e-5   # rad/s
C = 299792458.0             # m/s
K_DB = -228.599             # Boltzmann constant, dBW/K/Hz


# ---------------------------------------------------------------- data
def load_catalog(path_or_file):
    df = pd.read_csv(path_or_file)
    need = ["OBJECT_NAME", "NORAD_CAT_ID", "EPOCH", "MEAN_MOTION", "ECCENTRICITY",
            "INCLINATION", "RA_OF_ASC_NODE", "ARG_OF_PERICENTER", "MEAN_ANOMALY"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing columns: {', '.join(missing)}")
    df = df.dropna(subset=need).reset_index(drop=True)
    df["EPOCH"] = pd.to_datetime(df["EPOCH"], format="ISO8601")
    n = df["MEAN_MOTION"] * 2 * np.pi / 86400
    df["SMA_KM"] = (MU / n**2) ** (1 / 3)
    df["ALT_KM"] = df["SMA_KM"] - RE
    df["REGIME"] = np.select([df.ALT_KM < 2000, df.ALT_KM < 35000], ["LEO", "MEO"], "GEO")
    return df


# ---------------------------------------------------------------- orbit
def j2_rates(a, e, i, n):
    """Secular rates (rad/s) of RAAN, argument of perigee and mean anomaly."""
    p = a * (1 - e**2)
    k = 1.5 * n * J2 * (RE / p) ** 2
    raan_dot = -k * np.cos(i)
    argp_dot = k * (2 - 2.5 * np.sin(i) ** 2)
    # TLE mean motion already contains the J2 effect on mean anomaly
    return raan_dot, argp_dot, n


def solve_kepler(M, e, iterations=12):
    E = M.copy()
    for _ in range(iterations):
        E -= (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    return E


def propagate(sat, times):
    """ECI position (km), shape (N, 3). `times` is a DatetimeIndex in UTC."""
    dt = np.asarray((times - sat["EPOCH"]).total_seconds(), dtype=float)
    a, e = sat["SMA_KM"], sat["ECCENTRICITY"]
    i = np.radians(sat["INCLINATION"])
    n = sat["MEAN_MOTION"] * 2 * np.pi / 86400
    raan_dot, argp_dot, m_dot = j2_rates(a, e, i, n)
    raan = np.radians(sat["RA_OF_ASC_NODE"]) + raan_dot * dt
    argp = np.radians(sat["ARG_OF_PERICENTER"]) + argp_dot * dt
    M = np.mod(np.radians(sat["MEAN_ANOMALY"]) + m_dot * dt, 2 * np.pi)
    E = solve_kepler(M, e)
    xp = a * (np.cos(E) - e)
    yp = a * np.sqrt(1 - e**2) * np.sin(E)
    cO, sO, cw, sw, ci, si = np.cos(raan), np.sin(raan), np.cos(argp), np.sin(argp), np.cos(i), np.sin(i)
    x = (cO * cw - sO * sw * ci) * xp + (-cO * sw - sO * cw * ci) * yp
    y = (sO * cw + cO * sw * ci) * xp + (-sO * sw + cO * cw * ci) * yp
    z = (sw * si) * xp + (cw * si) * yp
    return np.column_stack([x, y, z])


def gmst(times):
    jd = np.asarray((times - pd.Timestamp("2000-01-01 12:00")).total_seconds(), dtype=float) / 86400
    return np.radians(np.mod(280.46061837 + 360.98564736629 * jd, 360))


def eci_to_ecef(r, times):
    th = gmst(times)
    c, s = np.cos(th), np.sin(th)
    return np.column_stack([c * r[:, 0] + s * r[:, 1], -s * r[:, 0] + c * r[:, 1], r[:, 2]])


def station_ecef(lat_deg, lon_deg, alt_km):
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    e2 = F * (2 - F)
    N = RE / np.sqrt(1 - e2 * np.sin(lat) ** 2)
    return np.array([(N + alt_km) * np.cos(lat) * np.cos(lon),
                     (N + alt_km) * np.cos(lat) * np.sin(lon),
                     (N * (1 - e2) + alt_km) * np.sin(lat)])


def subpoint(r_ecef):
    """Geocentric sub-satellite latitude and longitude in degrees."""
    lat = np.degrees(np.arctan2(r_ecef[:, 2], np.hypot(r_ecef[:, 0], r_ecef[:, 1])))
    lon = np.degrees(np.arctan2(r_ecef[:, 1], r_ecef[:, 0]))
    return lat, lon


def geometry(sat, times, lat, lon, alt_km):
    """Elevation (deg), azimuth (deg), slant range (km), range rate (km/s)."""
    def look(t):
        rel = eci_to_ecef(propagate(sat, t), t) - station_ecef(lat, lon, alt_km)
        la, lo = np.radians(lat), np.radians(lon)
        east = np.array([-np.sin(lo), np.cos(lo), 0])
        north = np.array([-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)])
        up = np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
        rng = np.linalg.norm(rel, axis=1)
        el = np.degrees(np.arcsin(np.clip(rel @ up / rng, -1, 1)))
        az = np.mod(np.degrees(np.arctan2(rel @ east, rel @ north)), 360)
        return el, az, rng

    el, az, rng = look(times)
    half = pd.Timedelta(seconds=0.5)
    range_rate = look(times + half)[2] - look(times - half)[2]
    return el, az, rng, range_rate


# ---------------------------------------------------------------- link
MODS = {"BPSK": 1, "QPSK": 2, "8PSK": 3, "16QAM": 4, "BFSK (non-coherent)": 1}


def db2lin(x):
    return 10 ** (np.asarray(x, dtype=float) / 10)


def lin2db(x):
    return 10 * np.log10(np.maximum(x, 1e-300))


def q(x):
    return 0.5 * erfc(x / np.sqrt(2))


def ber_awgn(ebn0_lin, mod):
    g = np.asarray(ebn0_lin, dtype=float)
    if mod in ("BPSK", "QPSK"):
        return q(np.sqrt(2 * g))
    if mod == "8PSK":
        return np.minimum(0.5, 2 / 3 * q(np.sqrt(6 * g) * np.sin(np.pi / 8)))
    if mod == "16QAM":
        return np.minimum(0.5, 3 / 4 * q(np.sqrt(0.8 * g)))
    return 0.5 * np.exp(-g / 2)


def _fading_grid(k_lin):
    """Grid and probability weights for the unit-mean fading power gain |h|^2."""
    x = np.logspace(-8, np.log10(60), 1500)
    scale = 1 / (2 * (k_lin + 1))
    cdf = ncx2.cdf(x / scale, 2, 2 * k_lin)
    w = np.diff(np.concatenate([[0.0], cdf]))
    mid = np.concatenate([[x[0] / 2], np.sqrt(x[:-1] * x[1:])])
    return mid, w / w.sum()


def fading_k(channel, k_db):
    """Linear Rician K factor; None means no fading (AWGN), 0 means Rayleigh."""
    if channel == "AWGN":
        return None
    return 0.0 if channel == "Rayleigh" else float(db2lin(k_db))


def average_ber_per(ebn0_db, mod, coding_gain_db, packet_bits, k_lin):
    """Average BER and packet error rate. Fading is constant over a packet."""
    g = db2lin(np.atleast_1d(ebn0_db) + coding_gain_db)
    if k_lin is None:
        h, w = np.array([1.0]), np.array([1.0])
    else:
        h, w = _fading_grid(k_lin)
    ber, per = np.empty(g.size), np.empty(g.size)
    for s in range(0, g.size, 200):
        p = ber_awgn(np.outer(g[s:s + 200], h), mod)
        ber[s:s + 200] = p @ w
        per[s:s + 200] = (-np.expm1(packet_bits * np.log1p(-np.minimum(p, 1 - 1e-12)))) @ w
    return ber, np.clip(per, 0, 1)


def outage(ebn0_db, threshold_db, k_lin):
    """P(instantaneous Eb/N0 < threshold)."""
    mean = db2lin(np.atleast_1d(ebn0_db))
    th = db2lin(threshold_db)
    if k_lin is None:
        return (mean < th).astype(float)
    return ncx2.cdf(th / mean * 2 * (k_lin + 1), 2, 2 * k_lin)


def bandwidth_hz(rb, mod, code_rate, rolloff):
    tones = 2 if mod.startswith("BFSK") else 1
    return tones * rb / (MODS[mod] * code_rate) * (1 + rolloff)


def link_budget(range_km, p):
    """p: dict of link parameters. Returns a dict of arrays in dB units."""
    d = np.atleast_1d(range_km) * 1000
    fspl = 20 * np.log10(4 * np.pi * d * p["freq_hz"] / C)
    cn0 = p["eirp_dbw"] - fspl - p["atm_db"] - p["rain_db"] - p["misc_db"] + p["gt_dbk"] - K_DB
    bw = bandwidth_hz(p["rb"], p["mod"], p["code_rate"], p["rolloff"])
    ebn0 = cn0 - 10 * np.log10(p["rb"])
    snr = cn0 - 10 * np.log10(bw)
    return {"fspl_db": fspl, "cn0_dbhz": cn0, "ebn0_db": ebn0, "snr_db": snr, "bw_hz": bw}


def evaluate(range_km, p):
    """All performance metrics for each slant range."""
    lb = link_budget(range_km, p)
    k = fading_k(p["channel"], p["k_db"])
    ber, per = average_ber_per(lb["ebn0_db"], p["mod"], p["coding_gain_db"], p["packet_bits"], k)
    lb["ber"] = ber
    lb["per"] = per
    lb["outage"] = outage(lb["ebn0_db"], p["threshold_db"], k)
    lb["goodput_bps"] = p["rb"] * (1 - per)
    lb["capacity_bps"] = lb["bw_hz"] * np.log2(1 + db2lin(lb["snr_db"]))
    return lb


def simulate(sat, start, hours, step_s, station, min_el, p):
    """Time-domain simulation of one satellite against one ground station."""
    times = pd.date_range(start, start + pd.Timedelta(hours=hours), freq=f"{step_s}s", inclusive="left")
    el, az, rng, rr = geometry(sat, times, *station)
    lat, lon = subpoint(eci_to_ecef(propagate(sat, times), times))
    df = pd.DataFrame({"time_utc": times, "elevation_deg": el, "azimuth_deg": az,
                       "range_km": rng, "sat_lat": lat, "sat_lon": lon,
                       "visible": el >= min_el,
                       "doppler_khz": -rr * 1000 / C * p["freq_hz"] / 1000,
                       "delay_ms": rng * 1000 / C * 1000})
    m = evaluate(rng, p)
    for key in ["fspl_db", "cn0_dbhz", "ebn0_db", "snr_db", "ber", "per", "outage",
                "goodput_bps", "capacity_bps"]:
        df[key] = m[key]
    return df


def passes(df, step_s):
    """One row per contact window."""
    group = (df.visible != df.visible.shift()).cumsum()
    rows = []
    for _, g in df[df.visible].groupby(group[df.visible]):
        rows.append({"start_utc": g.time_utc.iloc[0],
                     "stop_utc": g.time_utc.iloc[-1] + pd.Timedelta(seconds=step_s),
                     "duration_s": len(g) * step_s,
                     "max_elevation_deg": g.elevation_deg.max(),
                     "min_range_km": g.range_km.min(),
                     "mean_ebn0_db": g.ebn0_db.mean(),
                     "data_volume_Mbit": g.goodput_bps.sum() * step_s / 1e6})
    cols = ["start_utc", "stop_utc", "duration_s", "max_elevation_deg", "min_range_km",
            "mean_ebn0_db", "data_volume_Mbit"]
    return pd.DataFrame(rows, columns=cols)


def summary(df, step_s):
    v = df[df.visible]
    out = {"contacts": len(passes(df, step_s)),
           "contact_time_min": len(v) * step_s / 60,
           "access_pct": 100 * len(v) / len(df)}
    for name, col in [("mean_ebn0_db", "ebn0_db"), ("mean_snr_db", "snr_db"), ("mean_ber", "ber"),
                      ("mean_outage", "outage"), ("mean_delay_ms", "delay_ms")]:
        out[name] = v[col].mean() if len(v) else np.nan
    out["mean_throughput_bps"] = v.goodput_bps.mean() if len(v) else 0.0
    out["data_volume_Mbit"] = v.goodput_bps.sum() * step_s / 1e6
    return out


# ---------------------------------------------------------------- Monte Carlo
def constellation(mod):
    """Gray-coded unit-energy symbols, indexed by the integer value of the bits."""
    if mod == "BPSK":
        return np.array([1, -1], dtype=complex)
    if mod == "QPSK":
        return np.array([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j]) / np.sqrt(2)
    if mod == "8PSK":
        pts = np.empty(8, dtype=complex)
        for k in range(8):
            pts[k ^ (k >> 1)] = np.exp(2j * np.pi * k / 8)
        return pts
    if mod == "16QAM":
        lv = {0: -3, 1: -1, 3: 1, 2: 3}
        return np.array([lv[v >> 2] + 1j * lv[v & 3] for v in range(16)]) / np.sqrt(10)
    raise ValueError("Monte Carlo supports BPSK, QPSK, 8PSK and 16QAM")


def monte_carlo_ber(ebn0_db, mod, k_lin, n_bits=200_000, seed=1):
    """Bit-level simulation with coherent detection and perfect channel knowledge."""
    rng = np.random.default_rng(seed)
    pts, m = constellation(mod), MODS[mod]
    n = n_bits // m
    out = []
    for e in np.atleast_1d(ebn0_db):
        tx = rng.integers(0, 2**m, n)
        n0 = 1 / (m * db2lin(e))
        noise = np.sqrt(n0 / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
        h = np.ones(n, dtype=complex)
        if k_lin is not None:
            h = np.sqrt(k_lin / (k_lin + 1)) + np.sqrt(1 / (2 * (k_lin + 1))) * (
                rng.standard_normal(n) + 1j * rng.standard_normal(n))
        y = (h * pts[tx] + noise) / h
        rx = np.argmin(np.abs(y[:, None] - pts[None, :]), axis=1)
        x = tx ^ rx
        out.append(sum(((x >> b) & 1).sum() for b in range(m)) / (n * m))
    return np.array(out)
