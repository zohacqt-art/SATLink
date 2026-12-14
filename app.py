"""Streamlit front end.  Run:  streamlit run app.py"""
import datetime as dt
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import model as m
import sim
from defaults import DEFAULTS as D

HERE = Path(__file__).parent
DATASETS = {"Earth resources": "earth_resources.csv",
            "Disaster monitoring": "disaster_monitoring.csv",
            "Search and rescue (SARSAT), LEO only": "search_and_rescue.csv"}
COAST_URL = ("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/"
             "geojson/ne_110m_coastline.geojson")
BLUE, ORANGE = "#2f80ed", "#f2994a"

st.set_page_config(page_title="LEO-HAP-Ground Simulator", layout="wide")


@st.cache_data
def catalogue(src):
    return m.load_catalogue(src)


@st.cache_data(show_spinner="Simulating...")
def simulate(cat, names, params):
    res, pos = sim.run(cat, list(names), params)
    return res, pos, res.attrs["hap_hop"]


@st.cache_data(show_spinner="Loading coastlines...")
def fetch_coast():
    with urllib.request.urlopen(COAST_URL, timeout=10) as r:   # failures are not cached
        gj = json.load(r)
    lat, lon = [], []
    for f in gj["features"]:
        g = f["geometry"]
        for line in ([g["coordinates"]] if g["type"] == "LineString" else g["coordinates"]):
            lon += [p[0] for p in line] + [None]
            lat += [p[1] for p in line] + [None]
    return np.array(lat, float), np.array(lon, float)


def sphere_xyz(lat, lon, r):
    la, lo = np.radians(lat), np.radians(lon)
    return r * np.cos(la) * np.cos(lo), r * np.cos(la) * np.sin(lo), r * np.sin(la)


def line3d(x, y, z, color, width=3, name="", dash="solid", legend=True):
    return go.Scatter3d(x=x, y=y, z=z, mode="lines", name=name, showlegend=legend,
                        line=dict(color=color, width=width, dash=dash), hoverinfo="name")


def point3d(p, color, name, size=6, symbol="circle"):
    return go.Scatter3d(x=[p[0]], y=[p[1]], z=[p[2]], mode="markers+text", name=name, text=[name],
                        textposition="top center", textfont=dict(color="white"),
                        marker=dict(size=size, color=color, symbol=symbol))


def globe(seg, pos, P):
    """3D Earth, stars, orbit arc, HAP, ground station and animated links for one window."""
    R = m.RE
    traces = []
    rng = np.random.default_rng(0)
    s = rng.normal(size=(700, 3))
    s = s / np.linalg.norm(s, axis=1)[:, None] * R * 4
    traces.append(go.Scatter3d(x=s[:, 0], y=s[:, 1], z=s[:, 2], mode="markers", hoverinfo="skip",
                               showlegend=False, marker=dict(size=1.2, color="white", opacity=0.7)))
    la, lo = np.meshgrid(np.linspace(-90, 90, 61), np.linspace(-180, 180, 121))
    x, y, z = sphere_xyz(la, lo, R)
    for scale, color, op in ((1.0, "#0b3d6e", 1.0), (1.025, "#6fc3ff", 0.10)):   # ocean, atmosphere
        traces.append(go.Surface(x=x * scale, y=y * scale, z=z * scale, surfacecolor=np.zeros_like(x),
                                 colorscale=[[0, color], [1, color]], showscale=False, opacity=op,
                                 hoverinfo="skip", lighting=dict(ambient=0.75, diffuse=0.5, specular=0.1)))
    try:
        clat, clon = fetch_coast()
        traces.append(line3d(*sphere_xyz(clat, clon, R * 1.003), "#7ee08a", 2, "Coastlines", legend=False))
    except Exception:
        st.info("Coastlines could not be downloaded, so only a latitude/longitude grid is drawn.")
    for lat in range(-60, 90, 30):
        traces.append(line3d(*sphere_xyz(np.full(181, lat), np.linspace(-180, 180, 181), R * 1.002),
                             "rgba(255,255,255,0.18)", 1, legend=False))
    for lon in range(-180, 180, 30):
        traces.append(line3d(*sphere_xyz(np.linspace(-90, 90, 91), np.full(91, lon), R * 1.002),
                             "rgba(255,255,255,0.18)", 1, legend=False))

    gs = m.geodetic_to_ecef(P["gs_lat"], P["gs_lon"], 0) * 1.006
    hap = m.geodetic_to_ecef(P["hap_lat"], P["hap_lon"], 350)      # height exaggerated to be visible
    a, b = seg
    orbit = pos[a:b]
    traces.append(line3d(*orbit.T, ORANGE, 4, "Serving satellite track", "dot"))
    traces.append(point3d(gs, "#ff5c5c", "Ground station", 5, "diamond"))
    traces.append(point3d(hap, "#ffe066", "HAP", 6, "square"))
    traces.append(line3d(*np.array([hap, gs]).T, "#ffe066", 5, "HAP to ground link"))

    step = max(1, (b - a) // 80)
    idx = list(range(a, b, step))
    mid = a + int(np.argmax(res["elev_hap_deg"].iloc[a:b].to_numpy()))

    def moving(i):
        sat, on = pos[i], bool(res["visible"].iloc[i])
        line = np.array([sat, hap]) if on else np.full((2, 3), np.nan)
        return [point3d(sat, "white", res["satellite"].iloc[i] or "satellite", 7),
                line3d(*line.T, "#4ef0ff", 6, "Satellite to HAP link")]

    first = len(traces)
    traces += moving(mid)
    frames = [go.Frame(data=moving(i), traces=[first, first + 1],
                       name=res["time_utc"].iloc[i].strftime("%H:%M:%S")) for i in idx]
    fig = go.Figure(traces, frames=frames)
    axis = dict(visible=False, range=[-R * 2.4, R * 2.4])
    eye = m.geodetic_to_ecef(P["gs_lat"], P["gs_lon"] + 8, 0)
    eye = eye / np.linalg.norm(eye) * 0.85
    play = dict(frame=dict(duration=120, redraw=True), transition=dict(duration=0), fromcurrent=True)
    fig.update_layout(
        height=700, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="#02030a", font_color="white",
        uirevision="globe", legend=dict(x=0.01, y=0.99),
        scene=dict(xaxis=axis, yaxis=axis, zaxis=axis, bgcolor="#02030a", aspectmode="cube",
                   camera=dict(eye=dict(x=float(eye[0]), y=float(eye[1]), z=float(eye[2])))),
        updatemenus=[dict(type="buttons", x=0.02, y=0.08, direction="left", bgcolor="#1b2a4a",
                          buttons=[dict(label="Play", method="animate", args=[None, play]),
                                   dict(label="Pause", method="animate",
                                        args=[[None], dict(mode="immediate", frame=dict(duration=0))])])],
        sliders=[dict(x=0.15, len=0.83, y=0.08, currentvalue=dict(prefix="UTC "),
                      steps=[dict(label=f.name, method="animate",
                                  args=[[f.name], dict(mode="immediate", frame=dict(duration=0, redraw=True))])
                             for f in frames])])
    return fig


# ------------------------------------------------------------------ sidebar
P = dict(D)
sb = st.sidebar
sb.header("Scenario")
choice = sb.selectbox("Satellite dataset", list(DATASETS))
upload = sb.file_uploader("...or upload a newer CelesTrak GP CSV", type=["csv"])
cat, dropped = catalogue(upload if upload else str(HERE / "data" / DATASETS[choice]))
sb.caption(f"{len(cat)} LEO satellites used, {dropped} higher-orbit objects excluded.")
mode = sb.radio("Serving satellite", ["One satellite", "Best visible in dataset"])
all_names = list(cat["OBJECT_NAME"])
if mode == "One satellite":
    default = all_names.index("LANDSAT 8") if "LANDSAT 8" in all_names else 0
    names = (sb.selectbox("Satellite", all_names, index=default),)
else:
    names = tuple(all_names)

epoch = dt.datetime.fromtimestamp(D["t0"], dt.timezone.utc)
day = sb.date_input("Start date (UTC)", epoch.date())
clock = sb.time_input("Start time (UTC)", epoch.time())
P["t0"] = dt.datetime.combine(day, clock, tzinfo=dt.timezone.utc).timestamp()
age = abs(P["t0"] - cat["EPOCH"].median().timestamp()) / 86400
if age > 7:
    sb.warning(f"Orbit data are {age:.0f} days from the start date. Pass times will drift from reality.")
P["hours"] = sb.slider("Duration (hours)", 6, 72, D["hours"])
P["step"] = sb.select_slider("Time step (s)", [5, 10, 20, 30], D["step"])


def num(box, label, key, **kw):
    P[key] = box.number_input(label, value=float(D[key]), key=key, **kw)


with sb.expander("Ground station and HAP"):
    for lab, key in (("GS latitude", "gs_lat"), ("GS longitude", "gs_lon"), ("HAP latitude", "hap_lat"),
                     ("HAP longitude", "hap_lon"), ("HAP altitude (km)", "hap_alt")):
        num(st, lab, key, format="%.3f")
    P["min_el"] = st.slider("Minimum elevation (deg)", 5.0, 30.0, D["min_el"])
for title, i in (("Link 1: satellite to HAP", "1"), ("Link 2: HAP to ground", "2")):
    with sb.expander(title):
        num(st, "Frequency (GHz)", "f" + i, min_value=2.0, max_value=50.0)
        num(st, "Transmit power (dBW)", "pt" + i)
        num(st, "Transmit antenna gain (dBi)", "gt" + i)
        num(st, "Receive antenna gain (dBi)", "gr" + i)
        num(st, "System noise temperature (K)", "t" + i, min_value=20.0)
with sb.expander("Waveform and relay"):
    P["mod"] = st.selectbox("Modulation", list(m.MODS), index=1)
    P["relay"] = st.radio("HAP relay type", ["DF", "AF"], horizontal=True)
    P["bw"] = st.number_input("Bandwidth (MHz)", 1.0, 500.0, D["bw"] / 1e6) * 1e6
    num(st, "Roll-off", "rolloff", min_value=0.0, max_value=1.0)
    P["packet"] = st.number_input("Packet length (bits)", 64, 65536, D["packet"])
    P["th"] = st.slider("Outage SNR threshold (dB)", 0.0, 25.0, D["th"])
with sb.expander("Channel and weather", expanded=True):
    P["rain"] = float(st.slider("Rain rate at ground (mm/h)", 0, 100, 0))
    for lab, key, i in (("K-factor, satellite to HAP (dB)", "K1", 15), ("K-factor, HAP to ground (dB)", "K2", 10),
                        ("K-factor, direct link (dB)", "K_direct", 10)):
        P[key] = 10 ** (st.slider(lab, 0, 25, i) / 10)
    num(st, "Rain height (km)", "rain_h")
    num(st, "Zenith gas loss (dB)", "gas", min_value=0.0)
    num(st, "Miscellaneous loss per hop (dB)", "misc", min_value=0.0)

# ------------------------------------------------------------------ run
res, pos, hop2 = simulate(cat, names, P)
table = sim.passes(res)
summ = sim.summary(res, P["step"])

st.title("LEO → HAP → Ground Station link simulator")
c = st.columns(4)
vis = res[res["visible"]]
c[0].metric("Mean SNR, satellite hop", f"{vis['snr1_db'].mean():.1f} dB" if len(vis) else "no pass")
c[1].metric("Mean BER", f"{vis['ber'].mean():.2e}" if len(vis) else "-")
c[2].metric("Outage probability", f"{vis['outage'].mean():.1%}" if len(vis) else "-")
c[3].metric("Mean throughput", f"{vis['throughput_bps'].mean() / 1e6:.1f} Mbps" if len(vis) else "-")
st.caption(f"Averages over visible time. HAP-to-ground hop: {hop2['range_km']:.1f} km, "
           f"SNR {hop2['snr_db']:.1f} dB, rain loss {hop2['rain_db']:.1f} dB.")

tabs = st.tabs(["Space view", "Performance", "HAP vs direct", "BER validation", "Methodology", "Export"])

with tabs[0]:
    if table.empty:
        st.warning("No satellite rises above the minimum elevation. Try a longer duration or the whole dataset.")
    else:
        best = int(table["max_elev_deg"].idxmax())
        k = st.selectbox("Pass to view", range(len(table)), index=best, format_func=lambda i:
                         f"#{i + 1}  {table['start_utc'][i]:%d %b %H:%M} UTC, max elevation "
                         f"{table['max_elev_deg'][i]:.0f}°, {table['satellites'][i][:60]}")
        pad = int(240 / P["step"])
        seg = (max(0, table["i0"][k] - pad), min(len(res), table["i1"][k] + pad))
        if mode != "One satellite":          # keep one continuous arc on screen
            seg = (int(table["i0"][k]), int(table["i1"][k]))
        st.plotly_chart(globe(seg, pos, P), use_container_width=True)
        st.caption("Drag to rotate, scroll to zoom, press Play. HAP height is drawn much larger than real.")
        lat, lon = m.ecef_to_latlon(pos[seg[0]:seg[1]])
        flat = go.Figure([go.Scattergeo(lat=lat, lon=lon, mode="lines+markers", marker=dict(size=3, color=ORANGE),
                                        name="Ground track"),
                          go.Scattergeo(lat=[P["gs_lat"]], lon=[P["gs_lon"]], mode="markers+text",
                                        text=["Ground station"], textposition="bottom center",
                                        marker=dict(size=11, color="red"), name="Ground station")])
        flat.update_geos(projection_type="orthographic", projection_rotation=dict(lat=P["gs_lat"], lon=P["gs_lon"]),
                         showland=True, landcolor="#3c6e47", showocean=True, oceancolor="#0b3d6e",
                         showcountries=True)
        flat.update_layout(height=450, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(flat, use_container_width=True)

with tabs[1]:
    if not table.empty:
        k2 = st.selectbox("Pass to plot", range(len(table)), index=int(table["max_elev_deg"].idxmax()),
                          format_func=lambda i: f"#{i + 1}  {table['start_utc'][i]:%d %b %H:%M} UTC")
        s = res.iloc[table["i0"][k2]:table["i1"][k2]]
        fig = make_subplots(rows=5, cols=1, shared_xaxes=True, vertical_spacing=0.05, subplot_titles=(
            "Elevation from HAP (deg)", "SNR (dB)", "Bit error rate", "Outage probability", "Throughput (Mbps)"))
        def add(row, y, name, color, legend=False):
            fig.add_trace(go.Scatter(x=s["time_utc"], y=y, name=name, line=dict(color=color),
                                     showlegend=legend), row=row, col=1)
        add(1, s["elev_hap_deg"], "Elevation", BLUE)
        add(2, s["snr1_db"], "Satellite to HAP", BLUE, True)
        add(2, s["snr2_db"], "HAP to ground", "#27ae60", True)
        add(2, s["snr_direct_db"], "Direct", ORANGE, True)
        add(3, s["ber"].clip(1e-12), "LEO-HAP-GS", BLUE)
        add(3, s["ber_direct"].clip(1e-12), "Direct", ORANGE)
        add(4, s["outage"], "LEO-HAP-GS", BLUE)
        add(4, s["outage_direct"], "Direct", ORANGE)
        add(5, s["throughput_bps"] / 1e6, "LEO-HAP-GS", BLUE)
        add(5, s["throughput_direct_bps"] / 1e6, "Direct", ORANGE)
        fig.update_yaxes(type="log", exponentformat="power", row=3, col=1)
        fig.update_layout(height=1100, hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Blue = via HAP, orange = direct.")
        st.subheader("All passes")
        st.dataframe(table.drop(columns=["i0", "i1"]), hide_index=True, use_container_width=True)

with tabs[2]:
    st.dataframe(summ.style.format("{:.4g}"), use_container_width=True)
    st.subheader("Effect of rain")
    if st.button("Run rain sweep (0 to 80 mm/h)"):
        rows = []
        for rain in (0, 5, 10, 20, 30, 50, 80):
            r, _, _ = simulate(cat, names, dict(P, rain=float(rain)))
            sm = sim.summary(r, P["step"])
            for link in sm.columns:
                rows.append({"rain": rain, "link": link, "outage": sm[link]["Mean outage probability"],
                             "tp": sm[link]["Mean throughput (Mbps)"]})
        sw = pd.DataFrame(rows)
        fig = make_subplots(rows=1, cols=2, subplot_titles=("Outage probability", "Throughput (Mbps)"))
        for link, color in (("LEO-HAP-GS", BLUE), ("Direct LEO-GS", ORANGE)):
            d = sw[sw["link"] == link]
            fig.add_trace(go.Scatter(x=d["rain"], y=d["outage"], name=link, line=dict(color=color)), 1, 1)
            fig.add_trace(go.Scatter(x=d["rain"], y=d["tp"], name=link, showlegend=False,
                                     line=dict(color=color)), 1, 2)
        fig.update_xaxes(title_text="Rain rate (mm/h)")
        st.plotly_chart(fig, use_container_width=True)

with tabs[3]:
    st.write("Bit-level simulation (random bits, Gray mapping, Rician fading, noise) against the formula.")
    Kdb = st.slider("Rician K (dB)", 0, 25, 10, key="mc_k")
    mod = st.selectbox("Modulation to test", list(m.MODS), index=list(m.MODS).index(P["mod"]))
    if st.button("Run Monte Carlo"):
        e = np.arange(0, 21, 2.0)
        with st.spinner("Simulating bits..."):
            mc = m.monte_carlo_ber(e, mod, 10 ** (Kdb / 10))
        fine = np.linspace(0, 20, 101)
        fig = go.Figure([go.Scatter(x=fine, y=m.ber_rician(10 ** (fine / 10), mod, 10 ** (Kdb / 10)), name="Theory"),
                         go.Scatter(x=e, y=np.where(mc > 0, mc, np.nan), name="Monte Carlo", mode="markers",
                                    marker=dict(size=9))])
        fig.update_yaxes(type="log", title="BER", exponentformat="power")
        fig.update_xaxes(title="Mean Eb/N0 (dB)")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Points below about 1e-5 are noisy or missing because only 200,000 symbols are simulated. "
                   "8PSK and QAM formulas are approximations, loosest at low Eb/N0.")

with tabs[4]:
    st.markdown((HERE / "METHODOLOGY.md").read_text(encoding="utf-8"))

with tabs[5]:
    st.download_button("Full time series (CSV)", res.to_csv(index=False), "time_series.csv")
    st.download_button("Summary (CSV)", summ.to_csv(), "summary.csv")
    trace = res[res["visible"]]
    ns3 = pd.DataFrame({"time_s": trace["unix"] - P["t0"], "snr_db": trace["snr1_db"],
                        "throughput_bps": trace["throughput_bps"], "delay_ms": trace["delay_ms"],
                        "packet_error_rate": 1 - trace["throughput_bps"] /
                        (P["bw"] / (1 + P["rolloff"]) * m.MODS[P["mod"]][0])})
    st.download_button("Link trace for NS-3 (CSV)", ns3.to_csv(index=False), "ns3_link_trace.csv")
    st.caption("NS-3 does not read this by itself: your NS-3 script has to load it and set data rate, "
               "delay and error rate over time.")
    pick = st.selectbox("Satellite for GMAT script", sorted(set(names)))
    o = cat[cat["OBJECT_NAME"] == pick].iloc[0]
    M, e = np.radians(o["MEAN_ANOMALY"]), o["ECCENTRICITY"]
    E = M
    for _ in range(8):
        E -= (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    ta = np.degrees(2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))) % 360
    ep = o["EPOCH"].strftime("%d %b %Y %H:%M:%S.%f")[:-3]
    script = f"""% Approximate: CelesTrak mean elements (TEME) used as EarthMJ2000Eq Keplerian elements
Create Spacecraft Sat;
Sat.DateFormat = UTCGregorian;
Sat.Epoch = '{ep}';
Sat.CoordinateSystem = EarthMJ2000Eq;
Sat.DisplayStateType = Keplerian;
Sat.SMA = {m.semi_major_axis(o['MEAN_MOTION']):.4f};
Sat.ECC = {e:.8f};
Sat.INC = {o['INCLINATION']:.4f};
Sat.RAAN = {o['RA_OF_ASC_NODE']:.4f};
Sat.AOP = {o['ARG_OF_PERICENTER']:.4f};
Sat.TA = {ta:.4f};

Create ForceModel FM;
FM.CentralBody = Earth;
FM.PrimaryBodies = {{Earth}};
FM.GravityField.Earth.Degree = 2;
FM.GravityField.Earth.Order = 0;

Create Propagator Prop;
Prop.FM = FM;

Create ReportFile Report;
Report.Filename = 'orbit.txt';
Report.Add = {{Sat.UTCGregorian, Sat.Earth.Latitude, Sat.Earth.Longitude, Sat.Earth.Altitude}};

Create OrbitView View;
View.Add = {{Sat, Earth}};

BeginMissionSequence;
Propagate Prop(Sat) {{Sat.ElapsedDays = 1}};
"""
    st.download_button("GMAT script", script, "satellite.script")
    st.code(script, language="matlab")
