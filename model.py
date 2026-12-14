"""Mathematical model for a LEO satellite -> HAP -> ground station downlink."""
import numpy as np
import pandas as pd
from scipy.special import erfc
from scipy.stats import ncx2

MU = 398600.4418          # km^3/s^2
RE = 6378.137             # km
J2 = 1.08262668e-3
C = 299792458.0           # m/s
K_DB = -228.6             # Boltzmann constant, dBW/K/Hz
F_E2 = 6.69437999014e-3   # WGS-84 eccentricity squared

# name: (bits/symbol k, A, c)  so that  BER(g_b) = A/pi * int_0^{pi/2} exp(-c g_b / sin^2 t) dt
MODS = {
    "BPSK": (1, 1.0, 1.0),
    "QPSK": (2, 1.0, 1.0),
    "8PSK": (3, 2 / 3, 3 * np.sin(np.pi / 8) ** 2),
    "16QAM": (4, 0.75, 0.4),
    "64QAM": (6, 7 / 12, 1 / 7),
}


# ---------------------------------------------------------------- orbit
def load_catalogue(path):
    """Read a CelesTrak GP CSV and keep only LEO objects (period < 128 min)."""
    df = pd.read_csv(path)
    df["EPOCH"] = pd.to_datetime(df["EPOCH"], utc=True)
    total = len(df)
    df = df[df["MEAN_MOTION"] > 11.25].reset_index(drop=True)
    return df, total - len(df)


def semi_major_axis(mean_motion_rev_day):
    n = mean_motion_rev_day * 2 * np.pi / 86400
    return (MU / n**2) ** (1 / 3)


def propagate(el, unix_t):
    """Kepler propagation with J2 secular drift. Returns ECEF km, shape (len(unix_t), 3).

    Simpler than SGP4: good for link statistics, not for operational pass prediction.
    """
    dt = unix_t - el["EPOCH"].timestamp()
    n = el["MEAN_MOTION"] * 2 * np.pi / 86400
    a = semi_major_axis(el["MEAN_MOTION"])
    e = el["ECCENTRICITY"]
    i = np.radians(el["INCLINATION"])
    f = 1.5 * n * J2 * (RE / (a * (1 - e**2))) ** 2
    raan = np.radians(el["RA_OF_ASC_NODE"]) - f * np.cos(i) * dt
    argp = np.radians(el["ARG_OF_PERICENTER"]) + f / 2 * (5 * np.cos(i) ** 2 - 1) * dt
    # MEAN_MOTION_DOT in GP data is (dn/dt)/2 in rev/day^2
    M = np.radians(el["MEAN_ANOMALY"]) + n * dt + 2 * np.pi * el["MEAN_MOTION_DOT"] * (dt / 86400) ** 2
    E = M.copy()
    for _ in range(6):
        E -= (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
    r = a * (1 - e * np.cos(E))
    u = argp + nu
    x = r * (np.cos(raan) * np.cos(u) - np.sin(raan) * np.sin(u) * np.cos(i))
    y = r * (np.sin(raan) * np.cos(u) + np.cos(raan) * np.sin(u) * np.cos(i))
    z = r * np.sin(u) * np.sin(i)
    jd = unix_t / 86400 + 2440587.5
    th = np.radians((280.46061837 + 360.98564736629 * (jd - 2451545.0)) % 360)   # GMST
    return np.stack([x * np.cos(th) + y * np.sin(th), -x * np.sin(th) + y * np.cos(th), z], axis=1)


def geodetic_to_ecef(lat, lon, alt_km):
    la, lo = np.radians(lat), np.radians(lon)
    N = RE / np.sqrt(1 - F_E2 * np.sin(la) ** 2)
    return np.array([(N + alt_km) * np.cos(la) * np.cos(lo),
                     (N + alt_km) * np.cos(la) * np.sin(lo),
                     (N * (1 - F_E2) + alt_km) * np.sin(la)])


def ecef_to_latlon(p):
    lon = np.degrees(np.arctan2(p[:, 1], p[:, 0]))
    lat = np.degrees(np.arctan2(p[:, 2], (1 - F_E2) * np.hypot(p[:, 0], p[:, 1])))
    return lat, lon


def look(sat, lat, lon, alt_km):
    """Elevation (deg) and slant range (km) of sat positions seen from a site."""
    d = sat - geodetic_to_ecef(lat, lon, alt_km)
    rng = np.linalg.norm(d, axis=1)
    la, lo = np.radians(lat), np.radians(lon)
    up = np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    return np.degrees(np.arcsin(np.clip(d @ up / rng, -1, 1))), rng


# ---------------------------------------------------------------- channel
# ITU-R P.838-3, horizontal polarisation: f (GHz), k, alpha
_P838 = np.array([
    [2, 0.0000847, 1.0664], [4, 0.0001071, 1.6009], [6, 0.0007056, 1.5900],
    [8, 0.004115, 1.3905], [10, 0.01217, 1.2571], [12, 0.02386, 1.1825],
    [15, 0.04481, 1.1233], [20, 0.09164, 1.0568], [30, 0.2403, 0.9485],
    [40, 0.4431, 0.8673], [50, 0.6600, 0.8084]])


def rain_loss_db(f_ghz, rain_mm_h, elev_deg, station_alt_km, rain_height_km):
    elev = np.radians(np.maximum(elev_deg, 5.0))
    if rain_mm_h <= 0 or station_alt_km >= rain_height_km:
        return np.zeros_like(elev)
    lf = np.log(f_ghz)
    k = np.exp(np.interp(lf, np.log(_P838[:, 0]), np.log(_P838[:, 1])))
    alpha = np.interp(lf, np.log(_P838[:, 0]), _P838[:, 2])
    slant = (rain_height_km - station_alt_km) / np.sin(elev)
    reduction = 1 / (1 + slant * np.cos(elev) / (35 * np.exp(-0.015 * min(rain_mm_h, 100))))
    return k * rain_mm_h**alpha * slant * reduction


def link_budget(rng_km, elev_deg, f_ghz, bw_hz, pt_dbw, gt_dbi, gr_dbi, tsys_k,
                misc_db, zenith_gas_db, rain_mm_h, station_alt_km, rain_height_km):
    """Mean SNR (dB) and the loss terms. station_alt_km is the lower end of the path."""
    fspl = 92.45 + 20 * np.log10(f_ghz) + 20 * np.log10(rng_km)
    # gas absorption thins out with altitude (6 km scale height)
    gas = zenith_gas_db * np.exp(-station_alt_km / 6.0) / np.sin(np.radians(np.maximum(elev_deg, 5.0)))
    rain = rain_loss_db(f_ghz, rain_mm_h, elev_deg, station_alt_km, rain_height_km)
    pr = pt_dbw + gt_dbi + gr_dbi - fspl - gas - rain - misc_db
    noise = K_DB + 10 * np.log10(tsys_k) + 10 * np.log10(bw_hz)
    return {"snr_db": pr - noise, "fspl_db": fspl, "gas_db": gas, "rain_db": rain, "pr_dbw": pr}


# ---------------------------------------------------------------- performance
_t, _w = np.polynomial.legendre.leggauss(32)
_THETA = (_t + 1) * np.pi / 4
_WT = _w * np.pi / 4


def ber_awgn(g_b, mod):
    """BER at instantaneous Eb/N0 g_b (linear)."""
    _, A, c = MODS[mod]
    return A / 2 * erfc(np.sqrt(c * g_b))


def ber_rician(g_b_mean, mod, K):
    """Average BER over Rician fading (MGF method)."""
    _, A, c = MODS[mod]
    g = np.asarray(g_b_mean, float)[..., None]
    s = c / np.sin(_THETA) ** 2
    den = 1 + K + s * g
    mgf = (1 + K) / den * np.exp(-K * s * g / den)
    return A / np.pi * (mgf @ _WT)


def outage_rician(snr_mean, snr_th, K):
    """P(instantaneous SNR < threshold); linear inputs."""
    x = 2 * (K + 1) * snr_th / np.maximum(snr_mean, 1e-30)
    return ncx2.cdf(x, 2, 2 * K) if K > 0 else -np.expm1(-x / 2)


def fading_samples(K, n, seed):
    """Unit-mean |h|^2 samples of a Rician channel."""
    r = np.random.default_rng(seed)
    h = np.sqrt(K / (K + 1)) + (r.standard_normal(n) + 1j * r.standard_normal(n)) * np.sqrt(0.5 / (K + 1))
    return np.abs(h) ** 2


def evaluate(snr1_db, snr2_db, K1, K2, mod, rolloff, bw_hz, packet_bits, snr_th_db, relay="DF"):
    """End-to-end metrics per time step. snr2_db=None gives a single-hop (direct) link."""
    k = MODS[mod][0]
    rs = bw_hz / (1 + rolloff)
    rb = rs * k
    to_eb = bw_hz / rb                      # Eb/N0 = SNR * B / Rb
    th = 10 ** (snr_th_db / 10)
    g1 = 10 ** (np.asarray(snr1_db) / 10)
    single = snr2_db is None
    g2 = None if single else 10 ** (np.asarray(snr2_db) / 10)
    out = {k_: np.empty(len(g1)) for k_ in ("ber", "outage", "throughput_bps", "capacity_bps")}
    n = 2000
    h1, h2 = fading_samples(K1, n, 1), fading_samples(K2, n, 2)

    for s in range(0, len(g1), 500):        # chunked to limit memory
        sl = slice(s, s + 500)
        x1 = g1[sl, None] * h1
        if not single and relay == "AF":
            x2 = g2[sl, None] * h2
            x = x1 * x2 / (x1 + x2 + 1)
            p = ber_awgn(x * to_eb, mod)
            out["ber"][sl] = p.mean(1)
            out["outage"][sl] = (x < th).mean(1)
            per = -np.expm1(packet_bits * np.log1p(-np.minimum(p, 0.5)))
            out["throughput_bps"][sl] = rb * (1 - per.mean(1))
            out["capacity_bps"][sl] = bw_hz * np.log2(1 + x).mean(1)
            continue
        hops = [(g1[sl], x1, K1)]
        if not single:
            hops.append((g2[sl], g2[sl, None] * h2, K2))
        ber, ok, good, cap = 0, 1, 1, np.inf
        for gbar, x, K in hops:
            b = ber_rician(gbar * to_eb, mod, K)
            ber = ber + b - 2 * ber * b     # errors on exactly one hop
            ok = ok * (1 - outage_rician(gbar, th, K))
            p = ber_awgn(x * to_eb, mod)
            good = good * (1 - (-np.expm1(packet_bits * np.log1p(-np.minimum(p, 0.5)))).mean(1))
            cap = np.minimum(cap, bw_hz * np.log2(1 + x).mean(1))
        out["ber"][sl], out["outage"][sl] = ber, 1 - ok
        out["throughput_bps"][sl], out["capacity_bps"][sl] = rb * good, cap
    return out


# ---------------------------------------------------------------- Monte Carlo check
def _constellation(mod):
    k = MODS[mod][0]
    idx = np.arange(2**k)
    gray = idx ^ (idx >> 1)
    pts = np.empty(2**k, complex)
    if mod == "BPSK":
        pts[gray] = [1, -1]
    elif mod in ("QPSK", "8PSK"):
        pts[gray] = np.exp(1j * (2 * np.pi * idx / 2**k + (np.pi / 4 if k == 2 else 0)))
    else:
        side = 2 ** (k // 2)
        lv = np.arange(side) * 2 - side + 1
        g = np.arange(side) ^ (np.arange(side) >> 1)
        for a in range(side):
            for b in range(side):
                pts[(g[a] << (k // 2)) | g[b]] = lv[a] + 1j * lv[b]
    return pts / np.sqrt(np.mean(np.abs(pts) ** 2))


def monte_carlo_ber(ebn0_db, mod, K, n_sym=200_000, seed=7):
    """Bit-level simulation: Gray mapping, Rician fading with perfect CSI, AWGN."""
    r = np.random.default_rng(seed)
    pts, k = _constellation(mod), MODS[mod][0]
    res = []
    for e in ebn0_db:
        tx = r.integers(0, len(pts), n_sym)
        h = np.sqrt(K / (K + 1)) + (r.standard_normal(n_sym) + 1j * r.standard_normal(n_sym)) * np.sqrt(0.5 / (K + 1))
        n0 = 1 / (k * 10 ** (e / 10))
        noise = (r.standard_normal(n_sym) + 1j * r.standard_normal(n_sym)) * np.sqrt(n0 / 2)
        y = (h * pts[tx] + noise) / h
        rx = np.concatenate([np.argmin(np.abs(y[s:s + 20000, None] - pts), axis=1)
                             for s in range(0, n_sym, 20000)])
        diff = tx ^ rx
        res.append(sum(((diff >> b) & 1).sum() for b in range(k)) / (n_sym * k))
    return np.array(res)
