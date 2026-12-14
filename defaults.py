import datetime as dt
# Default scenario: ground station at NED University, Karachi
DEFAULTS = dict(
    hours=24, step=10, min_el=10.0,
    gs_lat=24.934, gs_lon=67.112, gs_alt=0.02, hap_lat=24.934, hap_lon=67.30, hap_alt=20.0,
    f1=8.2, pt1=13.0, gt1=15.0, gr1=30.0, t1=400.0,
    f2=8.4, pt2=-17.0, gt2=20.0, gr2=30.0, t2=500.0,
    bw=20e6, rolloff=0.25, mod="QPSK", packet=8192, th=10.0, relay="DF",
    K1=10 ** 1.5, K2=10.0, K_direct=10.0, gas=0.05, rain=0.0, rain_h=5.0, misc=1.0,
    t0=dt.datetime(2026, 11, 9, 7, 0, tzinfo=dt.timezone.utc).timestamp(),
)
