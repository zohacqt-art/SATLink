## Simulation methodology (Student 4)

**Architecture:** LEO satellite → High-Altitude Platform (HAP, about 20 km) → ground station, compared with a direct LEO → ground station link.

### Inputs
| Group | Inputs |
|---|---|
| Orbit | CelesTrak GP elements: epoch, mean motion, eccentricity, inclination, RAAN, argument of perigee, mean anomaly, mean motion rate |
| Geometry | Ground station and HAP latitude, longitude, altitude; minimum elevation |
| RF, per hop | Carrier frequency, transmit power, antenna gains, system noise temperature, bandwidth, miscellaneous loss |
| Channel | Rician K-factor per hop, rain rate, rain height, zenith gas attenuation |
| Waveform | Modulation, roll-off, packet length, outage SNR threshold, relay type (DF or AF) |
| Run | Start time, duration, time step |

### Outputs
Elevation, slant range, Doppler shift, propagation delay, SNR of each hop, BER, outage probability, throughput, capacity, pass list, delivered data volume.

### Steps
1. Read the orbital data and keep only LEO objects.
2. Propagate each orbit (Kepler + J2 secular drift) and rotate to Earth-fixed coordinates.
3. Compute elevation and range from the HAP and the ground station. At each time step, serve from the highest visible satellite.
4. Compute the link budget of each hop.
5. Apply Rician fading and the chosen modulation to get BER, outage, throughput and capacity.
6. Combine the two hops (DF or AF).
7. Summarise over passes and compare with the direct link.
8. Verify the BER formulas by bit-level Monte Carlo.

### Mathematical model
**Free-space path loss** (f in GHz, d in km): $L_{fs} = 92.45 + 20\\log_{10}f + 20\\log_{10}d$

**Mean SNR** (dB): $\\bar\\gamma = P_t + G_t + G_r - L_{fs} - L_{gas} - L_{rain} - L_{misc} - 10\\log_{10}(kTB)$

**Rain attenuation:** $L_{rain} = kR^{\\alpha} L_{slant}\\, r$, with $k,\\alpha$ from ITU-R P.838 (horizontal polarisation), $L_{slant}=(h_r-h_s)/\\sin\\theta$ and $r$ a simplified path reduction factor. A HAP above the rain height $h_r$ sees no rain on the satellite hop.

**Gas attenuation:** $L_{gas} = A_z e^{-h_s/6}/\\sin\\theta$

**Fading:** instantaneous SNR $\\gamma = \\bar\\gamma |h|^2$, where $h$ is Rician with factor $K$ and $E|h|^2=1$.

**Eb/N0:** $\\gamma_b = \\gamma B / R_b$, with $R_b = B\\log_2 M/(1+\\rho)$

**Average BER:** $P_b = \\dfrac{A}{\\pi}\\int_0^{\\pi/2} M_\\gamma\\!\\left(-\\dfrac{c}{\\sin^2\\phi}\\right)d\\phi$, where $M_\\gamma(s)=\\dfrac{1+K}{1+K-s\\bar\\gamma_b}\\exp\\dfrac{Ks\\bar\\gamma_b}{1+K-s\\bar\\gamma_b}$. (A, c) is (1, 1) for BPSK and QPSK, and approximate for 8PSK and QAM.

**Outage:** $P_{out} = \\Pr(\\gamma<\\gamma_{th}) = F_{\\chi'^2_2(2K)}\\big(2(K+1)\\gamma_{th}/\\bar\\gamma\\big)$

**Decode-and-forward:** $P_{out}=1-(1-P_{out,1})(1-P_{out,2})$, $P_b=P_1(1-P_2)+P_2(1-P_1)$

**Amplify-and-forward:** $\\gamma_{e2e}=\\gamma_1\\gamma_2/(\\gamma_1+\\gamma_2+1)$, averaged by Monte Carlo

**Throughput:** $T = R_b\\,E[(1-P_b(\\gamma))^{L}]$ for packets of $L$ bits (product over hops for DF)

**Capacity:** $C = \\min_{hops} E[B\\log_2(1+\\gamma)]$ for DF

### Assumptions and limits
- The orbit model is simpler than SGP4. Use it for performance statistics, not for scheduling real passes.
- Link budget values are representative assumptions, not the specifications of any listed satellite. The orbits are real; the radio is hypothetical.
- Uncoded modulation, perfect synchronisation, Doppler fully compensated, full-duplex relay, hops fade independently.
- The HAP is stationary. Scintillation, cloud attenuation and antenna pointing error are not modelled separately.
- The direct link uses the same satellite transmitter and the same receiver gain and noise temperature as the HAP, so that only the path differs.
