"""Shared simulation core for the Team 15 GPS spoofing/jamming testbed.

The physical model, parameters and the four processing functions (text_to_bits, demodulate_signal,
calc_aoa, apply_beamformer) are copied unchanged from net_sec_bench2.py so that every experiment
uses exactly the same signals and receiver processing as the main results.

make_block() builds one 112-bit block of received samples at both antennas for a chosen scenario,
the same way the main loop of net_sec_bench2.py does, with optional additions used by the
Monte Carlo detection study:
  * thermal receiver noise (independent at each antenna),
  * an unknown gain on the satellite signal (unmodeled antenna gain / multipath),
  * an inter-antenna phase calibration error.
With those three set to zero, make_block() reproduces net_sec_bench2.py sample for sample.
"""
import numpy as np

# ---- Physical constants and parameters (same values as net_sec_bench2.py) ----
c = 3e8                     # speed of light (m/s)
F_L1 = 1575.42e6            # GPS L1 frequency (Hz)
lambda_L1 = c / F_L1        # wavelength (~19.03 cm)

tx_sat_pwr = 50.0           # satellite transmit power (W)
tx_spoof_pwr = 3.2e-5       # spoofer transmit power (W)
tx_jammer_pwr = 25e-3       # jammer transmit power (W)

samples_per_bit = 20
sample_rate = 1e6           # 1 MHz sampling rate

baseline = lambda_L1 / 2    # half-wavelength two-antenna baseline along x
rx1_pos = np.array([0.0, 0.0, 0.0])
rx2_pos = np.array([baseline, 0.0, 0.0])

sat_altitude = 20200e3      # satellite range (m); pass is a circle of this radius in the x-z plane
spoof_pos = np.array([10000.0, 10000.0, 5.0])
jammer_start = np.array([10000.0, -10000.0, 5.0])
jammer_step = np.array([-25.0, 70.11, 0.0])   # jammer motion per pass step (truck/drone, ~50 mph)

msg_true = "SAT_DATA_TRUE "
msg_spoof = "SPOOF_SAT_DATA"

K_BOLTZMANN = 1.380649e-23
T_SYSTEM = 290.0            # K
THERMAL_NOISE_W = K_BOLTZMANN * T_SYSTEM * sample_rate   # kTB over the 1 MHz sample bandwidth


# ---- Functions copied unchanged from net_sec_bench2.py ----
def text_to_bits(text):
    bits = []
    for char in text:
        bin_str = format(ord(char), '08b')
        for b in bin_str:
            bits.append(1 if b == '1' else -1)
    return np.array(bits)


def demodulate_signal(rx_rf_signal, carrier_signal, channel_phase):
    # Coherently strip the carrier and peel away the tracked wavefront phase offset
    baseband_samples = rx_rf_signal * np.conj(carrier_signal) * np.exp(-1j * channel_phase)
    reshaped = baseband_samples.reshape(-1, samples_per_bit)
    integrated_bits = np.mean(reshaped, axis=1)
    return np.where(np.real(integrated_bits) >= 0, 1, -1)


def calc_aoa(rx1_signal, rx2_signal):
    # Extract structural phase delta by computing the complex vector mean
    cross_corr = np.mean(rx1_signal * np.conj(rx2_signal))
    phase_diff = np.angle(cross_corr)

    # Baseline is parallel to X-axis: phase_diff = 2*pi*(baseline/lambda)*cos(AoA)
    cos_aoa = (phase_diff * lambda_L1) / (2 * np.pi * baseline)
    aoa = np.arccos(np.clip(cos_aoa, -1.0, 1.0))
    return float(np.rad2deg(aoa))


def apply_beamformer(rx1, rx2, delta_phase_target, null_interference=True):
    # Steering vector for the desired signal direction
    a = np.array([1.0, np.exp(1j * delta_phase_target)])
    X = np.vstack([rx1, rx2])

    if not null_interference:
        # Standard Delay-and-Sum (maximizes gain toward satellite)
        w = a / 2.0
    else:
        # Adaptive MVDR Null-Steering (places a deep null on the jammer/spoofer)
        R = (X @ X.conj().T) / X.shape[1]
        R_inv = np.linalg.inv(R + 1e-18 * np.eye(2))
        w = (R_inv @ a) / (a.conj().T @ R_inv @ a)

    # Output is phase-aligned to Antenna 1 (Phase 0)
    return w.conj().T @ X


# ---- Shared signal model ----
bits_true = text_to_bits(msg_true)
bits_spoof = text_to_bits(msg_spoof)
tx_sym_true = np.repeat(bits_true, samples_per_bit)
tx_sym_spoof = np.repeat(bits_spoof, samples_per_bit)
N_samples = len(tx_sym_true)
t = np.arange(N_samples) / sample_rate
carrier = np.exp(1j * 2 * np.pi * 0.05 * t)


def sat_position(angle_deg):
    rad = np.deg2rad(angle_deg)
    return np.array([sat_altitude * np.cos(rad), 0.0, sat_altitude * np.sin(rad)])


def received_power(tx_pwr, src_pos, rx_pos):
    """Free-space power budget used throughout net_sec_bench2.py."""
    return tx_pwr / (4 * np.pi * np.linalg.norm(src_pos - rx_pos) ** 2)


def inter_antenna_phase(src_pos):
    """Phase of antenna 2 relative to antenna 1 for a source at src_pos (net_sec_bench2.py convention)."""
    u = (src_pos - rx1_pos) / np.linalg.norm(src_pos - rx1_pos)
    return (2 * np.pi / lambda_L1) * np.dot(rx2_pos - rx1_pos, u)


def satellite_power(angle_deg):
    return received_power(tx_sat_pwr, sat_position(angle_deg), rx1_pos)


def make_block(angle_deg, spoof=False, jam=False, spoof_pwr=tx_spoof_pwr, jam_pwr=tx_jammer_pwr,
               spoof_at=spoof_pos, jam_at=jammer_start, noise_w=0.0, sat_gain_db=0.0,
               phase_cal_err=0.0, rng=None, jammer_wave=None):
    """Received samples at both antennas for one 112-bit block.

    Returns (rx1, rx2, info). info holds the true inter-antenna phases and the nominal satellite power.
    jammer_wave can be passed in to reproduce net_sec_bench2.py's random draws exactly.
    """
    rng = np.random.default_rng() if rng is None else rng
    sat = sat_position(angle_deg)
    spoof_at = np.asarray(spoof_at, float)
    jam_at = np.asarray(jam_at, float)
    g = 10 ** (sat_gain_db / 20.0)                     # unknown satellite gain (amplitude)
    d_sat, d_spf, d_jam = inter_antenna_phase(sat), inter_antenna_phase(spoof_at), inter_antenna_phase(jam_at)

    rx1 = g * np.sqrt(2.0 * received_power(tx_sat_pwr, sat, rx1_pos)) * tx_sym_true * carrier
    rx2 = g * np.sqrt(2.0 * received_power(tx_sat_pwr, sat, rx2_pos)) * tx_sym_true * carrier * np.exp(1j * d_sat)
    if spoof:
        rx1 = rx1 + np.sqrt(2.0 * received_power(spoof_pwr, spoof_at, rx1_pos)) * tx_sym_spoof * carrier
        rx2 = rx2 + np.sqrt(2.0 * received_power(spoof_pwr, spoof_at, rx2_pos)) * tx_sym_spoof * carrier * np.exp(1j * d_spf)
    if jam:
        jw = jammer_wave if jammer_wave is not None else rng.normal(0, 1, N_samples) + 1j * rng.normal(0, 1, N_samples)
        rx1 = rx1 + np.sqrt(received_power(jam_pwr, jam_at, rx1_pos)) * jw * carrier
        rx2 = rx2 + np.sqrt(received_power(jam_pwr, jam_at, rx2_pos)) * jw * np.exp(1j * d_jam) * carrier
    if noise_w > 0:
        rx1 = rx1 + np.sqrt(noise_w / 2) * (rng.normal(size=N_samples) + 1j * rng.normal(size=N_samples))
        rx2 = rx2 + np.sqrt(noise_w / 2) * (rng.normal(size=N_samples) + 1j * rng.normal(size=N_samples))
    rx2 = rx2 * np.exp(1j * phase_cal_err)              # uncalibrated line bias between the two antennas
    info = dict(d_sat=d_sat, d_spoof=d_spf, d_jam=d_jam, sat_power=received_power(tx_sat_pwr, sat, rx1_pos))
    return rx1, rx2, info


def ber_percent(bits):
    return 100.0 * np.mean(bits != bits_true)
