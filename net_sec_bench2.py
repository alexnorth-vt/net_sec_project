import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Physical constants
c = 3e8              # Speed of light in m/s
F_L1 = 1575.42e6     # GPS L1 Frequency (1.57542 GHz)
lambda_L1 = c / F_L1 # Wavelength (~19.03 cm)

# Power levels for different transmitters, tuned to functional levels to make simulation interesting
tx_sat_pwr = 50.0          # Legitimate overhead satellite (50 Watts)
tx_spoof_pwr = 3.2e-5      # Calibrated spoofer power (32 microwatts)
tx_jammer_pwr = 25e-3      # Jammer power (25 milliwatts)

samples_per_bit = 20
sample_rate = 1e6          # 1 MHz digital sampling rate
np.random.seed(444)

# Dual-receiver antenna configuration (Baseline along the spatial X-axis)
baseline = lambda_L1 / 2
rx1_pos = np.array([0.0, 0.0, 0.0])
rx2_pos = np.array([baseline, 0.0, 0.0])

# Simulation geometric tracks
sat_altitude = 20200e3     # 20,200 km nominal GPS orbital altitude
angles_deg = np.linspace(10, 170, 100)

# Threat coordinate anchors (Fixed terrestrial line-of-sight units)
spoof_pos = np.array([10000.0, 10000.0, 5.0])
jammer_pos = np.array([10000.0, -10000.0, 5.0])

# helper functions for up/down converting of the sent information into a bit stream and back
def text_to_bits(text):
    bits = []
    for char in text:
        bin_str = format(ord(char), '08b')
        for b in bin_str:
            bits.append(1 if b == '1' else -1)
    return np.array(bits)

def bits_to_text(bits):
    chars = []
    for i in range(0, len(bits), 8):
        byte = bits[i:i+8]
        if len(byte) < 8: break
        byte_str = ''.join(['1' if b == 1 else '0' for b in byte])
        try:
            chars.append(chr(int(byte_str, 2)))
        except ValueError:   # not reachable for 8-bit groups of +/-1; kept as a safe fallback
            chars.append('.')
    return ''.join(chars)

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

# Initialize matching message lengths to prevent truncation errors
msg_true = "SAT_DATA_TRUE "
msg_spoof = "SPOOF_SAT_DATA"
bits_true = text_to_bits(msg_true)
bits_spoof = text_to_bits(msg_spoof)

tx_sym_true = np.repeat(bits_true, samples_per_bit)
tx_sym_spoof = np.repeat(bits_spoof, samples_per_bit)

N_samples = len(tx_sym_true)
t = np.arange(N_samples) / sample_rate
carrier = np.exp(1j * 2 * np.pi * 0.05 * t)

# Metric performance storage structures
AoA_results = pd.DataFrame(columns=['Angle', 'AoA_Clean', 'AoA_Spoofed', 'AoA_Jammed'])
ber_clean_hist = []
ber_spoofed_hist = []
ber_jammed_hist = []
rx1_hist = []
rx2_hist = []
bf_spoof_hist = []
bf_jam_hist = []

# Main loop to simulate satellite pass and evaluate AoA and BER metrics
# Generate signals for clean, spoofed, and jammed scenarios across the satellite elevation angles
# Combine and calculate the AoA and BER for each scenario, storing results for later visualization
for angle in angles_deg:
    rad = np.deg2rad(angle)
    sat_pos = np.array([sat_altitude * np.cos(rad), 0, sat_altitude * np.sin(rad)])

    # Absolute 3D link ranges
    dist_rx1 = np.linalg.norm(sat_pos - rx1_pos)
    dist_rx2 = np.linalg.norm(sat_pos - rx2_pos)
    dist_spoof_rx1 = np.linalg.norm(spoof_pos - rx1_pos)
    dist_spoof_rx2 = np.linalg.norm(spoof_pos - rx2_pos)
    dist_jammer_rx1 = np.linalg.norm(jammer_pos - rx1_pos)
    dist_jammer_rx2 = np.linalg.norm(jammer_pos - rx2_pos)

    # Free Space Path Loss Power Budgets (Watts received)
    rx1_signal_strength = tx_sat_pwr / (4 * np.pi * dist_rx1**2)
    rx2_signal_strength = tx_sat_pwr / (4 * np.pi * dist_rx2**2)
    rx1_spoof_strength = tx_spoof_pwr / (4 * np.pi * dist_spoof_rx1**2)
    rx2_spoof_strength = tx_spoof_pwr / (4 * np.pi * dist_spoof_rx2**2)
    rx1_jammer_strength = tx_jammer_pwr / (4 * np.pi * dist_jammer_rx1**2)
    rx2_jammer_strength = tx_jammer_pwr / (4 * np.pi * dist_jammer_rx2**2)

    # Calculate incoming line-of-sight unit spatial directional vectors
    sat_vec = (sat_pos - rx1_pos) / np.linalg.norm(sat_pos - rx1_pos)
    spoof_vec = (spoof_pos - rx1_pos) / np.linalg.norm(spoof_pos - rx1_pos)
    jam_vec = (jammer_pos - rx1_pos) / np.linalg.norm(jammer_pos - rx1_pos)

    # Relative path phase projections (Antenna 1 serves as Phase 0 Anchor)
    baseline_vector = rx2_pos - rx1_pos
    delta_phase_sat = (2 * np.pi / lambda_L1) * np.dot(baseline_vector, sat_vec)
    delta_phase_spf = (2 * np.pi / lambda_L1) * np.dot(baseline_vector, spoof_vec)
    delta_phase_jam = (2 * np.pi / lambda_L1) * np.dot(baseline_vector, jam_vec)

    # Build physical RF signal voltage structures striking the array
    rx1_clean = np.sqrt(2.0 * rx1_signal_strength) * tx_sym_true * carrier
    rx2_clean = np.sqrt(2.0 * rx2_signal_strength) * tx_sym_true * carrier * np.exp(1j * delta_phase_sat)

    rx1_spoof = np.sqrt(2.0 * rx1_spoof_strength) * tx_sym_spoof * carrier
    rx2_spoof = np.sqrt(2.0 * rx2_spoof_strength) * tx_sym_spoof * carrier * np.exp(1j * delta_phase_spf)

    # Coherent broadband jammer sequence
    jammer_wave = np.random.normal(0, 1, N_samples) + 1j * np.random.normal(0, 1, N_samples)
    rx1_jam = np.sqrt(rx1_jammer_strength) * jammer_wave * carrier
    rx2_jam = np.sqrt(rx2_jammer_strength) * jammer_wave * np.exp(1j * delta_phase_jam) * carrier

    # FIX (P3 review): removed the "bf AoA" signals. They rebuilt the spoofer and jammer with the
    # satellite's phase (delta_phase_sat), so the AoA computed from them matched the clean arc by
    # construction, not because of beamforming. A 2-antenna beamformer outputs one channel, so there
    # is no AoA to measure after it. AoA is now measured on the real two-antenna mixtures below.


    # Create composite environmental wave mixtures
    rx1_spoofed = rx1_clean + rx1_spoof
    rx2_spoofed = rx2_clean + rx2_spoof
    rx1_jammed = rx1_clean + rx1_jam
    rx2_jammed = rx2_clean + rx2_jam

    # Dynamic Tracking Loop Oscillator Reference Phase Channels
    if rx1_spoof_strength > rx1_signal_strength:
        tracking_phase2 = delta_phase_spf
    else:
        tracking_phase2 = delta_phase_sat

    # Calculate spatial Angle of Arrival tracking curves
    aoa_clean = calc_aoa(rx1_clean, rx2_clean)
    aoa_spoofed = calc_aoa(rx1_spoofed, rx2_spoofed)
    aoa_jammed = calc_aoa(rx1_jammed, rx2_jammed)
    
    # Append results to the DataFrame
    iter_df = pd.DataFrame([{'Angle': angle, 'AoA_Clean': aoa_clean, 'AoA_Spoofed': aoa_spoofed, 'AoA_Jammed': aoa_jammed}])
    AoA_results = pd.concat([AoA_results, iter_df], ignore_index=True)

    # Demodulate bit streams across the receiver tracking subsystems
    rx1_clean_bits   = demodulate_signal(rx1_clean, carrier, 0.0)
    rx2_clean_bits   = demodulate_signal(rx2_clean, carrier, delta_phase_sat)
    
    # Process the spoofed channel using the expected satellite reference tracking frame
    rx1_spoofed_bits = demodulate_signal(rx1_spoofed, carrier, 0.0)
    rx2_spoofed_bits = demodulate_signal(rx2_spoofed, carrier, delta_phase_sat)
    
    rx1_jammed_bits  = demodulate_signal(rx1_jammed, carrier, 0.0)
    rx2_jammed_bits  = demodulate_signal(rx2_jammed, carrier, delta_phase_sat)

    # --- Dual-Antenna Normalized Bit Error Rate (BER %) ---
    total_bits_tested = 2 * len(bits_true)

    # Clean Stream Check
    err_clean = np.sum(rx1_clean_bits != bits_true) + np.sum(rx2_clean_bits != bits_true)
    ber_clean_hist.append((err_clean / total_bits_tested) * 100.0)

    # Measure how much the unaligned spoofer phase breaks the tracking plane data
    err_spoof = np.sum(rx1_spoofed_bits != bits_true) + np.sum(rx2_spoofed_bits != bits_true)
    ber_spoofed_hist.append((err_spoof / total_bits_tested) * 100.0)

    # Jammer Stream Check
    err_jammed = np.sum(rx1_jammed_bits != bits_true) + np.sum(rx2_jammed_bits != bits_true)
    ber_jammed_hist.append((err_jammed / total_bits_tested) * 100.0)

    err_rx1 = np.sum(rx1_spoofed_bits != bits_true)
    err_rx2 = np.sum(rx2_spoofed_bits != bits_true)

    rx1_hist.append((err_rx1 / len(bits_true)) * 100.0)
    rx2_hist.append((err_rx2 / len(bits_true)) * 100.0)

    # Novel implementation - beamforming the two antennas to null the jammer and recover the spoofed signal
    rx_jam_beamformed = apply_beamformer(rx1_jammed, rx2_jammed, delta_phase_sat, null_interference=True)
    rx_spoof_beamformed = apply_beamformer(rx1_spoofed, rx2_spoofed, delta_phase_sat, null_interference=True)
    # Get BER and AoA of beamformed
    bits_bf_spoofed = demodulate_signal(rx_spoof_beamformed, carrier, channel_phase=0.0)
    bits_bf_jammed  = demodulate_signal(rx_jam_beamformed, carrier, channel_phase=0.0)

    # FIX (P3 review): the beamformer output is ONE channel, so divide by len(bits_true), not
    # 2*len(bits_true); and the jammed history now stores err_bf_jam (it stored err_bf_spoof before).
    err_bf_spoof = np.sum(bits_bf_spoofed != bits_true)
    bf_spoof_hist.append((err_bf_spoof / len(bits_true)) * 100)

    err_bf_jam = np.sum(bits_bf_jammed != bits_true)
    bf_jam_hist.append((err_bf_jam / len(bits_true)) * 100)

    # Move the jammer closer to receiver to simulate being mounted on a truck or drone
    # Assuming that the jammer is moving straight at the receiver doesn't change anything interesting
    # If satellite pass takes 10 minutes directly overhead, 1 degree of satellite movement is 3.33 seconds,
    # Moving jammer at 50mph across the ground, giving range of AoA for testing
    jammer_pos[0] -= 25
    jammer_pos[1] += 70.11

# Plotting the AoA and BER results for visual analysis
plt.figure(figsize=(15, 6))

# Group by the master dataframe to isolate uniquely logged steps
grouped_results = AoA_results.groupby('Angle').mean().reset_index()

# Extract arrays directly from the grouped frame to guarantee matching element sizes
angles_plot    = grouped_results['Angle'].to_numpy()
aoa_clean_plot = grouped_results['AoA_Clean'].to_numpy()
aoa_spoof_plot = grouped_results['AoA_Spoofed'].to_numpy()
aoa_jam_plot   = grouped_results['AoA_Jammed'].to_numpy()

# Dynamically size the difference matrix to match the current exact vector length
diffs = np.abs(np.diff(aoa_spoof_plot, prepend=aoa_spoof_plot[0]))
aoa_spoof_masked = np.where(diffs > 50.0, np.nan, aoa_spoof_plot)

# Slice or adjust the BER tracking arrays to perfectly match the unified step length
num_steps = len(angles_plot)
ber_clean_plot = np.array(ber_clean_hist)[:num_steps]
ber_spf_plot   = np.array(ber_spoofed_hist)[:num_steps]
ber_jam_plot   = np.array(ber_jammed_hist)[:num_steps]

# --- Subplot Left: Spatial AoA Tracking Trends ---
plt.subplot(1, 2, 1)
plt.plot(angles_plot, aoa_clean_plot, color='green', linewidth=2.5, label='Clean Satellite Arc')
#plt.plot(angles_plot, aoa_spoof_masked, color='orange', linestyle='--', linewidth=2, label='Spoofed Track History')
#plt.plot(angles_plot, aoa_jam_plot, color='red', alpha=0.7, label='Jammed Signal Track')

#plt.plot(angles_plot, aoa_spoof_masked, color='orange', linestyle='--', linewidth=2, label='Spoofed Track History')
plt.plot(angles_plot, aoa_jam_plot, color='red', alpha=0.7, label='Jammed Signal Track')

plt.xlabel('Satellite Elevation Angle (Degrees)', fontsize=11)
plt.ylabel('Calculated Wavefront AoA (Degrees)', fontsize=11)
plt.title('Antenna Phase-Interferometry Spatial Tracker', fontsize=12, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.legend(loc='lower left')

# --- Subplot Right: Continuous BER Tracking Trends ---
plt.subplot(1, 2, 2)
#plt.plot(angles_plot, ber_clean_plot, color='green', linewidth=2.5, label='Clean Channel BER')
#plt.plot(angles_plot, ber_spf_plot, color='orange', linestyle='--', linewidth=2, label='Spoofed Channel BER')
#plt.plot(angles_plot, ber_jam_plot, color='red', alpha=0.8, label='Jammed Channel BER')

plt.plot(angles_plot, ber_clean_plot, color='green', linewidth=2.5, label='Clean Channel BER')
#plt.plot(angles_plot, np.array(bf_spoof_hist)[:num_steps], color='orange', linestyle='--', linewidth=2, label='Spoofed Channel BER')
plt.plot(angles_plot, np.array(bf_jam_hist)[:num_steps], color='red', alpha=0.8, label='Jammed BER after MVDR')

#plt.plot(angles_plot, np.array(rx1_hist)[:num_steps], color='blue', linewidth=2.5, label='Receiver 1 BER')
#plt.plot(angles_plot, np.array(rx2_hist)[:num_steps], color='purple', linewidth=2.5, label='Receiver 2 BER')

plt.xlabel('Satellite Elevation Angle (Degrees)', fontsize=11)
plt.ylabel('Bit Error Rate (BER %)', fontsize=11)
plt.title('Telemetry Link Quality Monitor Metrics', fontsize=12, fontweight='bold')
plt.ylim(-5, 105)
plt.grid(True, alpha=0.3)
plt.legend(loc='upper right')

plt.tight_layout()
# Save the figure so it can be regenerated without a display (report figure; see README)
os.makedirs('figures', exist_ok=True)
plt.savefig('figures/testbed_aoa_ber.png', dpi=200, bbox_inches='tight')
plt.show()