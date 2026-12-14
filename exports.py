"""Generate GMAT and NS-3 input files from the selected satellite and link."""
import re

import pandas as pd

import satsim as s


def _true_anomaly_deg(mean_anomaly_deg, e):
    import numpy as np
    E = s.solve_kepler(np.radians(np.array([mean_anomaly_deg], dtype=float)), e)[0]
    nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
    return float(np.degrees(nu) % 360)


def gmat_script(sat, station, min_el, start, hours):
    """GMAT script covering epoch -> end of the analysis window."""
    lat, lon, alt = station
    days = (start + pd.Timedelta(hours=hours) - sat["EPOCH"]).total_seconds() / 86400
    epoch = sat["EPOCH"].strftime("%d %b %Y %H:%M:%S.%f")[:-3]
    return f"""% {sat['OBJECT_NAME']}  (NORAD {sat['NORAD_CAT_ID']})
% Initial state uses TLE/OMM mean elements as Keplerian elements (approximation).
Create Spacecraft Sat;
Sat.DateFormat = UTCGregorian;
Sat.Epoch = '{epoch}';
Sat.CoordinateSystem = EarthMJ2000Eq;
Sat.DisplayStateType = Keplerian;
Sat.SMA = {sat['SMA_KM']:.4f};
Sat.ECC = {sat['ECCENTRICITY']:.8f};
Sat.INC = {sat['INCLINATION']:.4f};
Sat.RAAN = {sat['RA_OF_ASC_NODE']:.4f};
Sat.AOP = {sat['ARG_OF_PERICENTER']:.4f};
Sat.TA = {_true_anomaly_deg(sat['MEAN_ANOMALY'], sat['ECCENTRICITY']):.4f};

Create ForceModel FM;
FM.CentralBody = Earth;
FM.PrimaryBodies = {{Earth}};
FM.GravityField.Earth.PotentialFile = 'JGM2.cof';
FM.GravityField.Earth.Degree = 2;
FM.GravityField.Earth.Order = 0;
FM.Drag = None;

Create Propagator Prop;
Prop.FM = FM;
Prop.Type = RungeKutta89;
Prop.InitialStepSize = 30;
Prop.MaxStep = 60;

Create GroundStation GS;
GS.CentralBody = Earth;
GS.StateType = Spherical;
GS.HorizonReference = Ellipsoid;
GS.Location1 = {lat:.4f};
GS.Location2 = {lon % 360:.4f};
GS.Location3 = {alt:.4f};
GS.MinimumElevationAngle = {min_el:.1f};

Create ContactLocator CL;
CL.Target = Sat;
CL.Observers = {{GS}};
CL.OccultingBodies = {{}};
CL.Filename = 'contacts.txt';
CL.UseEntireInterval = true;
CL.StepSize = 10;

Create ReportFile RF;
RF.Filename = 'ephemeris.txt';
RF.Add = {{Sat.UTCGregorian, Sat.Earth.Latitude, Sat.Earth.Longitude, Sat.Earth.Altitude}};

BeginMissionSequence;
Propagate Prop(Sat) {{Sat.ElapsedDays = {days:.6f}}};
"""


def parse_gmat_contacts(text):
    stamp = r"(\d{2} \w{3} \d{4} \d{2}:\d{2}:\d{2}\.\d{3})"
    rows = re.findall(stamp + r"\s+" + stamp + r"\s+([\d.]+)", text)
    return pd.DataFrame([{"start_utc": pd.to_datetime(a, format="%d %b %Y %H:%M:%S.%f"),
                          "stop_utc": pd.to_datetime(b, format="%d %b %Y %H:%M:%S.%f"),
                          "duration_s": float(d)} for a, b, d in rows],
                        columns=["start_utc", "stop_utc", "duration_s"])


def ns3_scenarios(df, p, n=8):
    """Pick n operating points from low to high elevation among visible samples."""
    v = df[df.visible].sort_values("elevation_deg")
    if v.empty:
        return pd.DataFrame(columns=["elevation_deg", "range_km", "delay_ms", "per", "rate_bps"])
    idx = sorted({round(i * (len(v) - 1) / max(n - 1, 1)) for i in range(n)})
    out = v.iloc[idx][["elevation_deg", "range_km", "delay_ms", "per"]].copy()
    out["rate_bps"] = p["rb"]
    return out.reset_index(drop=True)


def ns3_script(scen, packet_bits):
    rows = ",\n".join(
        f"    {{{r.elevation_deg:.3f}, {r.delay_ms:.6f}, {r.per:.8g}, {r.rate_bps:.1f}}}"
        for r in scen.itertuples())
    size = max(int(packet_bits // 8), 16)
    return f"""// Satellite link in ns-3. Save as scratch/sat-link.cc, then: ./ns3 run sat-link
// Delay and packet error rate per scenario come from the Python model.
#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/flow-monitor-module.h"
#include "ns3/internet-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"
#include <fstream>
#include <iostream>

using namespace ns3;

struct Scenario {{ double elevation, delayMs, per, rateBps; }};

int main(int argc, char* argv[])
{{
  uint32_t packets = 5000;              // packets offered per scenario
  CommandLine cmd;
  cmd.AddValue("packets", "packets per scenario", packets);
  cmd.Parse(argc, argv);

  const uint32_t payload = {size};        // bytes
  const std::vector<Scenario> scenarios = {{
{rows}
  }};

  std::ofstream out("ns3_results.csv");
  out << "elevation_deg,python_per,ns3_per,ns3_throughput_bps,ns3_delay_ms\\n";

  for (const auto& sc : scenarios)
  {{
    NodeContainer nodes;
    nodes.Create(2);                    // 0 = transmitter, 1 = receiver

    PointToPointHelper p2p;
    p2p.SetDeviceAttribute("DataRate", DataRateValue(DataRate(static_cast<uint64_t>(sc.rateBps))));
    p2p.SetChannelAttribute("Delay", TimeValue(Seconds(sc.delayMs / 1000.0)));
    p2p.SetDeviceAttribute("Mtu", UintegerValue(payload + 100));  // no IP fragmentation
    NetDeviceContainer dev = p2p.Install(nodes);

    Ptr<RateErrorModel> em = CreateObject<RateErrorModel>();
    em->SetUnit(RateErrorModel::ERROR_UNIT_PACKET);
    em->SetRate(sc.per);
    dev.Get(1)->SetAttribute("ReceiveErrorModel", PointerValue(em));

    InternetStackHelper stack;
    stack.Install(nodes);
    Ipv4AddressHelper ip;
    ip.SetBase("10.1.1.0", "255.255.255.0");
    Ipv4InterfaceContainer ifc = ip.Assign(dev);

    const uint16_t port = 9000;
    PacketSinkHelper sink("ns3::UdpSocketFactory", InetSocketAddress(Ipv4Address::GetAny(), port));
    sink.Install(nodes.Get(1)).Start(Seconds(0.0));

    // Offer 95% of the line rate, counting UDP/IP/PPP headers (30 bytes)
    const double appRate = 0.95 * sc.rateBps * payload / (payload + 30.0);
    const double duration = packets * payload * 8.0 / appRate;
    OnOffHelper src("ns3::UdpSocketFactory", InetSocketAddress(ifc.GetAddress(1), port));
    src.SetConstantRate(DataRate(static_cast<uint64_t>(appRate)), payload);
    ApplicationContainer app = src.Install(nodes.Get(0));
    app.Start(Seconds(1.0));
    app.Stop(Seconds(1.0 + duration));

    FlowMonitorHelper fmh;
    Ptr<FlowMonitor> monitor = fmh.InstallAll();
    Simulator::Stop(Seconds(duration + 5.0));
    Simulator::Run();

    for (const auto& [id, st] : monitor->GetFlowStats())
    {{
      const double per = st.txPackets ? 1.0 - double(st.rxPackets) / st.txPackets : 1.0;
      const double thr = st.rxPackets ? st.rxPackets * payload * 8.0 / duration : 0.0;
      const double dly = st.rxPackets ? st.delaySum.GetSeconds() * 1000.0 / st.rxPackets : 0.0;
      out << sc.elevation << "," << sc.per << "," << per << "," << thr << "," << dly << "\\n";
      std::cout << "el=" << sc.elevation << " PER=" << per << " thr=" << thr << " bps\\n";
    }}
    Simulator::Destroy();
  }}
  return 0;
}}
"""
