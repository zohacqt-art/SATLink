"""Simulation pipeline: geometry -> link budget -> metrics. No UI code here."""
import numpy as np
import pandas as pd
import model as m


def run(cat, names, p):
    """cat: LEO catalogue; names: candidate satellites; p: parameter dict."""
    t = p["t0"] + np.arange(0, p["hours"] * 3600 + p["step"], p["step"])
    n = len(t)
    sel = cat[cat["OBJECT_NAME"].isin(names)]
    best_el = np.full(n, -90.0)
    pos, who, rng, rrate = np.zeros((n, 3)), np.full(n, "", dtype=object), np.zeros(n), np.zeros(n)
    for _, el_row in sel.iterrows():          # serve from the highest satellite seen by the HAP
        x = m.propagate(el_row, t)
        el, r = m.look(x, p["hap_lat"], p["hap_lon"], p["hap_alt"])
        take = el > best_el
        best_el[take], pos[take], rng[take] = el[take], x[take], r[take]
        who[take] = el_row["OBJECT_NAME"]
        rrate[take] = np.gradient(r, p["step"])[take]

    gs_el, gs_rng = m.look(pos, p["gs_lat"], p["gs_lon"], p["gs_alt"])
    hap_pos = m.geodetic_to_ecef(p["hap_lat"], p["hap_lon"], p["hap_alt"])[None, :]
    h_el, h_rng = m.look(hap_pos, p["gs_lat"], p["gs_lon"], p["gs_alt"])

    vis = best_el >= p["min_el"]
    dvis = gs_el >= p["min_el"]
    res = pd.DataFrame({"time_utc": pd.to_datetime(t, unit="s", utc=True), "unix": t,
                        "satellite": who, "visible": vis, "elev_hap_deg": best_el, "range_km": rng,
                        "elev_gs_deg": gs_el,
                        "doppler_khz": -rrate * 1000 / m.C * p["f1"] * 1e9 / 1e3,
                        "delay_ms": (rng + h_rng[0]) * 1000 / m.C * 1000})

    common = dict(zenith_gas_db=p["gas"], rain_mm_h=p["rain"], rain_height_km=p["rain_h"],
                  misc_db=p["misc"], bw_hz=p["bw"])
    l1 = m.link_budget(rng[vis], best_el[vis], p["f1"], pt_dbw=p["pt1"], gt_dbi=p["gt1"],
                       gr_dbi=p["gr1"], tsys_k=p["t1"], station_alt_km=p["hap_alt"], **common)
    l2 = m.link_budget(h_rng[0], h_el[0], p["f2"], pt_dbw=p["pt2"], gt_dbi=p["gt2"],
                       gr_dbi=p["gr2"], tsys_k=p["t2"], station_alt_km=p["gs_alt"], **common)
    snr2 = np.full(vis.sum(), l2["snr_db"])
    args = dict(mod=p["mod"], rolloff=p["rolloff"], bw_hz=p["bw"], packet_bits=p["packet"],
                snr_th_db=p["th"])
    e2e = m.evaluate(l1["snr_db"], snr2, p["K1"], p["K2"], relay=p["relay"], **args)

    for col in ("snr1_db", "snr2_db", "ber", "outage", "throughput_bps", "capacity_bps", "snr_direct_db",
                "ber_direct", "outage_direct", "throughput_direct_bps"):
        res[col] = np.nan
    res.loc[vis, "snr1_db"] = l1["snr_db"]
    res.loc[vis, "snr2_db"] = snr2
    for key, val in e2e.items():
        res.loc[vis, key] = val

    # Baseline: same satellite straight to the ground station, same receiver as the HAP
    if dvis.any():
        ld = m.link_budget(gs_rng[dvis], gs_el[dvis], p["f1"], pt_dbw=p["pt1"], gt_dbi=p["gt1"],
                           gr_dbi=p["gr1"], tsys_k=p["t1"], station_alt_km=p["gs_alt"], **common)
        d = m.evaluate(ld["snr_db"], None, p["K_direct"], 0, **args)
        res.loc[dvis, "snr_direct_db"] = ld["snr_db"]
        for key in ("ber", "outage", "throughput_bps"):
            res.loc[dvis, key.replace("throughput_bps", "throughput") + "_direct" +
                    ("_bps" if key == "throughput_bps" else "")] = d[key]
    res.attrs["hap_hop"] = {"range_km": float(h_rng[0]), "elev_deg": float(h_el[0]),
                            "snr_db": float(np.ravel(l2["snr_db"])[0]), "rain_db": float(np.ravel(l2["rain_db"])[0])}
    return res, pos


def passes(res):
    v = res["visible"].to_numpy()
    edges = np.flatnonzero(np.diff(np.r_[0, v.astype(int), 0]))
    rows = []
    for a, b in zip(edges[::2], edges[1::2]):
        s = res.iloc[a:b]
        step = res["unix"].iloc[1] - res["unix"].iloc[0]
        rows.append({"pass": len(rows) + 1, "start_utc": s["time_utc"].iloc[0], "duration_min": len(s) * step / 60,
                     "satellites": ", ".join(dict.fromkeys(s["satellite"])), "max_elev_deg": s["elev_hap_deg"].max(),
                     "mean_snr1_db": s["snr1_db"].mean(), "data_MB": s["throughput_bps"].sum() * step / 8e6,
                     "i0": a, "i1": b})
    cols = ["pass", "start_utc", "duration_min", "satellites", "max_elev_deg", "mean_snr1_db", "data_MB", "i0", "i1"]
    return pd.DataFrame(rows, columns=cols)


def summary(res, step):
    v = res["visible"]
    d = res["elev_gs_deg"].notna() & res["snr_direct_db"].notna()
    out = {}
    for label, mask, suf, snr in (("LEO-HAP-GS", v, "", "snr1_db"), ("Direct LEO-GS", d, "_direct", "snr_direct_db")):
        s = res[mask]
        tp = "throughput" + suf + "_bps"
        out[label] = {"Visible time (min)": mask.sum() * step / 60,
                      "Mean SNR, satellite hop (dB)": s[snr].mean(),
                      "Mean BER": s["ber" + suf].mean(),
                      "Mean outage probability": s["outage" + suf].mean(),
                      "Mean throughput (Mbps)": s[tp].mean() / 1e6,
                      "Data delivered (GB)": s[tp].sum() * step / 8e9}
    return pd.DataFrame(out)
