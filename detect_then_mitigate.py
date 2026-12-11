"""Team 15 - detect, then mitigate: Monte Carlo evaluation of two spoofing/jamming detectors
followed by MVDR null-steering, on the same signal model as net_sec_bench2.py (via sim_core.py).

Detector A (baseline, one antenna) - C/N0 monitor:
    estimate C/N0 on antenna 1 (signal power from the bit-integrated samples, noise density from the
    spread of samples within each bit, as a real receiver must) and alarm when it differs from the value
    expected for the satellite position by more than a threshold, in either direction: a rise points to
    a spoofer adding power, a drop to a jammer raising the noise floor.
Detector B (two antennas) - phase-residual check (core idea of Montgomery et al. 2009):
    compare the measured inter-antenna phase with the phase expected from the satellite's known
    position and alarm when the difference is larger than a threshold.
Mitigation - the team's MVDR beamformer (apply_beamformer), reported as BER after the null.

Fairness (P2 plan): both thresholds are set on the SAME benign calibration runs to the SAME false-
alarm target, and every detector is scored on identical benign and attack trials. Rates are reported
as counts. Run:  python detect_then_mitigate.py      (writes results/ and figures/; about 10-20 s)

Modeling choices that are assumptions (all are parameters below; see the sensitivity table):
  * receiver noise = thermal kTB at 290 K over the 1 MHz sample rate;
  * benign C/N0 varies by an unknown satellite gain, Gaussian with SIGMA_GAIN_DB (antenna pattern,
    multipath), which Detector A cannot predict;
  * the two antennas have a residual phase calibration error, Gaussian with SIGMA_PHASE_DEG;
  * one detection decision per 112-bit block (2.24 ms), no multi-epoch counter.
"""
import os, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sim_core as sc

# ------------------------------- experiment parameters -------------------------------
SEED = 2026
FPR_TARGET = 0.01            # equal false-alarm target for both detectors (P2 plan: fixed FPR, e.g. 1%)
N_CAL = 2000                 # benign runs used to set thresholds
N_TEST_BENIGN = 2000         # separate benign runs used to measure the false-alarm rate
N_ATTACK = 1000              # attack runs per condition
NOISE_W = sc.THERMAL_NOISE_W # kTB, 290 K, 1 MHz
SIGMA_GAIN_DB = 2.0          # ASSUMPTION: benign C/N0 uncertainty seen by Detector A (dB)
SIGMA_PHASE_DEG = 5.0        # ASSUMPTION: residual inter-antenna calibration error (deg)
ANGLE_RANGE = (10.0, 170.0)  # satellite position along the pass, drawn uniformly per trial
POWER_ADVANTAGES_DB = [-9, -6, -3, 0, 1.16, 3, 6, 9, 12]   # spoofer power over satellite at the receiver
# spoofer's angle from the antenna baseline (x axis), from geometry; the satellite's angle equals its pass angle
SPOOF_CONE_DEG = float(np.degrees(np.arccos((sc.spoof_pos - sc.rx1_pos)[0] / np.linalg.norm(sc.spoof_pos - sc.rx1_pos))))
TEAM_SPOOF_PA_DB = 10 * np.log10(sc.received_power(sc.tx_spoof_pwr, sc.spoof_pos, sc.rx1_pos) / sc.satellite_power(90))

os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


# ------------------------------------ detectors ------------------------------------
def cn0_dbhz(rx1):
    """C/N0 estimate on antenna 1. The receiver does not know its noise level: it estimates the noise
    variance from the spread of samples around each bit's mean (a jammer raises it; a bit-synchronous
    spoofer does not), and the signal power from the bit means minus their share of that noise."""
    bb = (rx1 * np.conj(sc.carrier)).reshape(-1, sc.samples_per_bit)
    I = bb.mean(axis=1)
    m = sc.samples_per_bit
    noise_var = np.mean(np.abs(bb - I[:, None]) ** 2) * m / (m - 1)      # unbiased within-bit variance
    p_sig = max(np.mean(np.abs(I) ** 2) - noise_var / m, 1e-300)
    return 10 * np.log10(p_sig / (noise_var / sc.sample_rate))


def expected_cn0_dbhz(angle_deg, noise_w):
    return 10 * np.log10(2.0 * sc.satellite_power(angle_deg) / (noise_w / sc.sample_rate))


def detector_a_signed(rx1, angle_deg, noise_w):
    """Measured minus expected C/N0 (dB). The expected value uses the receiver's nominal (calibrated) noise level."""
    return cn0_dbhz(rx1) - expected_cn0_dbhz(angle_deg, noise_w)


def detector_a_stat(rx1, rx2, angle_deg, noise_w):
    """|measured - expected| C/N0 in dB (two-sided: spoofing raises it, jamming lowers it)."""
    return abs(detector_a_signed(rx1, angle_deg, noise_w))


def detector_b_stat(rx1, rx2, angle_deg, noise_w):
    """|measured - expected| inter-antenna phase, in degrees."""
    measured = np.angle(np.mean(rx1 * np.conj(rx2)))
    expected = -sc.inter_antenna_phase(sc.sat_position(angle_deg))
    return np.degrees(np.abs(wrap(measured - expected)))


# -------------------------------------- trials --------------------------------------
def draw_nuisance(rng, sigma_gain_db, sigma_phase_deg, angle_range=ANGLE_RANGE):
    angle = rng.uniform(*angle_range)
    return angle, rng.normal(0, sigma_gain_db), np.radians(rng.normal(0, sigma_phase_deg))


def spoof_tx_for_advantage(pa_db, angle_deg=90.0):
    """Spoofer transmit power giving a power advantage pa_db over the satellite at antenna 1."""
    p_rx = sc.satellite_power(angle_deg) * 10 ** (pa_db / 10)
    return p_rx * 4 * np.pi * np.linalg.norm(sc.spoof_pos - sc.rx1_pos) ** 2


def run_trials(n, rng, kind="benign", pa_db=None, sigma_gain_db=SIGMA_GAIN_DB, sigma_phase_deg=SIGMA_PHASE_DEG,
               mitigate=False, angle_range=ANGLE_RANGE):
    rows = []
    spoof_pwr = spoof_tx_for_advantage(pa_db) if kind == "spoof" else sc.tx_spoof_pwr
    for _ in range(n):
        angle, gain_db, phase_err = draw_nuisance(rng, sigma_gain_db, sigma_phase_deg, angle_range)
        jam_at = sc.jammer_start + rng.integers(0, 100) * sc.jammer_step      # anywhere on the team's jammer track
        rx1, rx2, info = sc.make_block(angle, spoof=(kind == "spoof"), jam=(kind == "jam"), spoof_pwr=spoof_pwr,
                                       jam_at=jam_at, noise_w=NOISE_W, sat_gain_db=gain_db,
                                       phase_cal_err=phase_err, rng=rng)
        a_signed = detector_a_signed(rx1, angle, NOISE_W)
        row = dict(angle=angle, A=abs(a_signed), A_signed=a_signed, B=detector_b_stat(rx1, rx2, angle, NOISE_W),
                   sep_deg=angle - SPOOF_CONE_DEG)
        if mitigate:
            d = info["d_sat"]            # steer toward the satellite's known direction
            row["ber_1ant"] = sc.ber_percent(sc.demodulate_signal(rx1, sc.carrier, 0.0))
            row["ber_das"] = sc.ber_percent(sc.demodulate_signal(sc.apply_beamformer(rx1, rx2, d, False), sc.carrier, 0.0))
            row["ber_mvdr"] = sc.ber_percent(sc.demodulate_signal(sc.apply_beamformer(rx1, rx2, d, True), sc.carrier, 0.0))
        rows.append(row)
    return pd.DataFrame(rows)


def thresholds_from(cal):
    return {k: float(np.quantile(cal[k], 1 - FPR_TARGET)) for k in ("A", "B")}


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def fmt(k, n):
    return f"{k}/{n} ({100 * k / n:.1f}%)"


def roc(benign, attack):
    thr = np.unique(np.concatenate([benign, attack]))[::-1]
    fpr = np.array([np.mean(benign >= t) for t in thr]); tpr = np.array([np.mean(attack >= t) for t in thr])
    fpr = np.concatenate([[0], fpr, [1]]); tpr = np.concatenate([[0], tpr, [1]])
    # AUC = P(attack stat > benign stat), ties count half (Mann-Whitney)
    allv = np.concatenate([benign, attack]); ranks = pd.Series(allv).rank().to_numpy()
    auc = (ranks[len(benign):].sum() - len(attack) * (len(attack) + 1) / 2) / (len(benign) * len(attack))
    return fpr, tpr, auc


# ------------------------------------- main run -------------------------------------
def main():
    t0 = time.time()
    ss = np.random.SeedSequence(SEED)
    streams = [np.random.default_rng(s) for s in ss.spawn(64)]
    nxt = iter(streams)

    cal = run_trials(N_CAL, next(nxt), "benign")
    thr = thresholds_from(cal)
    test = run_trials(N_TEST_BENIGN, next(nxt), "benign", mitigate=True)
    fa = {k: int((test[k] > thr[k]).sum()) for k in ("A", "B")}

    # --- detection vs spoofer power advantage ---
    det_rows, attack_sets = [], {}
    for pa in POWER_ADVANTAGES_DB:
        att = run_trials(N_ATTACK, next(nxt), "spoof", pa_db=pa)
        attack_sets[pa] = att
        for k in ("A", "B"):
            hits = int((att[k] > thr[k]).sum()); lo, hi = wilson(hits, N_ATTACK)
            det_rows.append(dict(detector=k, power_advantage_db=pa, detected=hits, trials=N_ATTACK,
                                 rate=hits / N_ATTACK, ci_low=lo, ci_high=hi))
    det = pd.DataFrame(det_rows); det.to_csv("results/detection_vs_power.csv", index=False)

    # --- geometry: concentrate satellite positions around the spoofer's angle (45 deg from the baseline) ---
    geo = run_trials(4000, next(nxt), "spoof", pa_db=6.0, mitigate=True, angle_range=(15.0, 75.0))
    geo.to_csv("results/geometry_trials.csv", index=False)

    # --- team scenarios with mitigation: spoofer as in net_sec_bench2.py (+1.2 dB) and the team jammer ---
    team_sp = run_trials(N_ATTACK, next(nxt), "spoof", pa_db=TEAM_SPOOF_PA_DB, mitigate=True)
    team_jm = run_trials(N_ATTACK, next(nxt), "jam", mitigate=True)

    # --- sensitivity to the two assumptions ---
    sens_rows = []
    for sg in [0.5, 1.0, 2.0, 3.0]:
        r = next(nxt); c = run_trials(N_CAL, r, "benign", sigma_gain_db=sg); tA = np.quantile(c["A"], 1 - FPR_TARGET)
        for pa in [TEAM_SPOOF_PA_DB, 6.0]:
            a = run_trials(N_ATTACK, r, "spoof", pa_db=pa, sigma_gain_db=sg)
            sens_rows.append(dict(detector="A", assumption="sigma_gain_db", value=sg, power_advantage_db=round(pa, 2),
                                  detected=int((a["A"] > tA).sum()), trials=N_ATTACK))
    for sp in [2.0, 5.0, 10.0, 20.0]:
        r = next(nxt); c = run_trials(N_CAL, r, "benign", sigma_phase_deg=sp); tB = np.quantile(c["B"], 1 - FPR_TARGET)
        for pa in [TEAM_SPOOF_PA_DB, 6.0]:
            a = run_trials(N_ATTACK, r, "spoof", pa_db=pa, sigma_phase_deg=sp)
            sens_rows.append(dict(detector="B", assumption="sigma_phase_deg", value=sp, power_advantage_db=round(pa, 2),
                                  detected=int((a["B"] > tB).sum()), trials=N_ATTACK))
    sens = pd.DataFrame(sens_rows); sens.to_csv("results/sensitivity.csv", index=False)

    # --- computation per block (efficiency) ---
    rx1, rx2, info = sc.make_block(60.0, spoof=True, noise_w=NOISE_W, rng=next(nxt))
    def timeit(f, n=2000):
        s = time.perf_counter(); [f() for _ in range(n)]; return (time.perf_counter() - s) / n * 1e6
    cost = dict(A=timeit(lambda: detector_a_stat(rx1, rx2, 60.0, NOISE_W)),
                B=timeit(lambda: detector_b_stat(rx1, rx2, 60.0, NOISE_W)),
                MVDR=timeit(lambda: sc.apply_beamformer(rx1, rx2, info["d_sat"], True)))

    # ---------------------------------- figures ----------------------------------
    COL = {"A": "#5c5a55", "B": "#e5741f"}
    NAME = {"A": "Detector A: C/N₀ monitor (1 antenna)", "B": "Detector B: phase check (2 antennas)"}
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e4e3df", "axes.axisbelow": True})
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    for k in ("A", "B"):
        d = det[det.detector == k]
        ax.plot(d.power_advantage_db, 100 * d.rate, color=COL[k], lw=2, marker="o", ms=6, mec="white", label=NAME[k])
        ax.fill_between(d.power_advantage_db, 100 * d.ci_low, 100 * d.ci_high, color=COL[k], alpha=0.15, lw=0)
    ax.axvline(TEAM_SPOOF_PA_DB, color="#52514e", lw=0.8, ls=":")
    ax.text(TEAM_SPOOF_PA_DB + 0.2, 4, "team scenario", fontsize=8, color="#52514e")
    ax.set_xlabel("Spoofer power advantage over satellite (dB)"); ax.set_ylabel(f"Detection rate (%) at {FPR_TARGET:.0%} false alarms")
    ax.set_ylim(-2, 102); ax.legend(loc="center right", frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig("figures/detection_vs_power.png", dpi=220); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(6.5, 3.2), sharey=True)
    for ax, pa in zip(axs, [0, 6]):
        for k in ("A", "B"):
            f, tp, auc = roc(test[k].to_numpy(), attack_sets[pa][k].to_numpy())
            ax.plot(100 * f, 100 * tp, color=COL[k], lw=2, label=f"{k}  (AUC {auc:.2f})")
        ax.plot([0, 100], [0, 100], color="#b5b3ad", lw=0.8, ls="--")
        ax.set_title(f"Spoofer {pa:+d} dB", loc="left", fontsize=9); ax.set_xlabel("False-alarm rate (%)")
        ax.legend(loc="lower right", frameon=False, fontsize=8)
    axs[0].set_ylabel("Detection rate (%)")
    fig.tight_layout(); fig.savefig("figures/roc.png", dpi=220); plt.close(fig)

    bins = np.arange(-30, 31, 2.0); mid = (bins[:-1] + bins[1:]) / 2
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.9), sharex=True)
    for k in ("A", "B"):
        rate = [100 * np.mean(geo[(geo.sep_deg >= lo) & (geo.sep_deg < hi)][k] > thr[k]) for lo, hi in zip(bins[:-1], bins[1:])]
        axs[0].plot(mid, rate, color=COL[k], lw=2, marker="o", ms=3.5, mec="white", label=k)
    ber = [geo[(geo.sep_deg >= lo) & (geo.sep_deg < hi)].ber_mvdr.mean() for lo, hi in zip(bins[:-1], bins[1:])]
    axs[1].plot(mid, ber, color="#98405d", lw=2, marker="o", ms=3.5, mec="white")
    axs[0].set_ylabel("Detection rate (%)"); axs[0].set_ylim(-2, 102); axs[0].legend(loc="lower left", frameon=False, fontsize=8, title="Detector", title_fontsize=8)
    axs[1].set_ylabel("BER after MVDR (%)"); axs[1].set_ylim(-1, 30)
    axs[0].set_title("Detection, spoofer +6 dB", loc="left", fontsize=9); axs[1].set_title("Mitigation, same runs", loc="left", fontsize=9)
    for ax in axs: ax.set_xlabel("Satellite \u2212 spoofer angle (\u00b0)")
    fig.tight_layout(); fig.savefig("figures/detection_blind_zone.png", dpi=220); plt.close(fig)

    # ---------------------------------- summary ----------------------------------
    def mit(df, name):
        aB = df.B > thr["B"]; aA = df.A > thr["A"]
        return (f"| {name} | {fmt(int(aA.sum()), len(df))} | {fmt(int(aB.sum()), len(df))} | "
                f"{df.ber_1ant.mean():.2f} | {df.ber_das.mean():.2f} | {df.ber_mvdr.mean():.2f} | "
                f"{df[~aB].ber_mvdr.mean() if (~aB).any() else float('nan'):.2f} |")
    blind = geo[(geo.sep_deg.abs() <= 7)]; outside = geo[(geo.sep_deg.abs() > 7)]
    lines = [
        "# Detect-then-mitigate results", "",
        f"Seed {SEED}. Noise: kTB at 290 K over 1 MHz. Satellite position uniform over {ANGLE_RANGE[0]:.0f}-{ANGLE_RANGE[1]:.0f} deg per trial.",
        f"Assumptions: benign C/N0 uncertainty sigma = {SIGMA_GAIN_DB} dB; antenna phase calibration error sigma = {SIGMA_PHASE_DEG} deg; one decision per 112-bit block.",
        "",
        f"## Thresholds (set on {N_CAL} benign runs for a {FPR_TARGET:.0%} false-alarm target)",
        f"- Detector A alarms when C/N0 is more than {thr['A']:.2f} dB above or below the value expected for the satellite position.",
        f"- Detector B alarms when the inter-antenna phase is more than {thr['B']:.2f} deg from the expected phase.",
        "",
        f"## False alarms on {N_TEST_BENIGN} separate benign runs",
        f"- Detector A: {fmt(fa['A'], N_TEST_BENIGN)}", f"- Detector B: {fmt(fa['B'], N_TEST_BENIGN)}",
        f"- MVDR on benign runs: mean BER {test.ber_mvdr.mean():.2f}% (no attack present)",
        "",
        f"## Detection rate vs. spoofer power advantage ({N_ATTACK} attack runs each)",
        "| Power advantage (dB) | Detector A | Detector B |", "|---|---|---|",
    ]
    for pa in POWER_ADVANTAGES_DB:
        a = det[(det.detector == "A") & (det.power_advantage_db == pa)].iloc[0]; b = det[(det.detector == "B") & (det.power_advantage_db == pa)].iloc[0]
        lines.append(f"| {pa:+.2f} | {fmt(int(a.detected), N_ATTACK)} | {fmt(int(b.detected), N_ATTACK)} |")
    lines += ["", "## ROC area under the curve",
              "| Spoofer | Detector A | Detector B |", "|---|---|---|"]
    for pa in [-3, 0, 6]:
        aucA = roc(test.A.to_numpy(), attack_sets[pa].A.to_numpy())[2]; aucB = roc(test.B.to_numpy(), attack_sets[pa].B.to_numpy())[2]
        lines.append(f"| {pa:+d} dB | {aucA:.3f} | {aucB:.3f} |")
    lines += ["", "## Geometry: spoofer +6 dB",
              "(4000 runs with the satellite within 30 deg of the spoofer's angle)",
              f"- Within 7 deg: Detector B {fmt(int((blind.B > thr['B']).sum()), len(blind))} detected; MVDR BER {blind.ber_mvdr.mean():.2f}%",
              f"- Beyond 7 deg: Detector B {fmt(int((outside.B > thr['B']).sum()), len(outside))} detected; MVDR BER {outside.ber_mvdr.mean():.2f}%",
              f"- Detector A over the same runs: {fmt(int((geo.A > thr['A']).sum()), len(geo))} detected (power-based, geometry-independent)",
              f"- Jammer runs flagged by Detector A through a C/N0 DROP: {int(((team_jm.A > thr['A']) & (team_jm.A_signed < 0)).sum())}/{len(team_jm)}",
              "", "## Team scenarios: detection, then mitigation (mean BER %)",
              "| Scenario | Detector A alarms | Detector B alarms | BER 1 antenna | BER delay-and-sum | BER MVDR | BER MVDR when B missed |",
              "|---|---|---|---|---|---|---|",
              mit(team_sp, f"Spoofer {TEAM_SPOOF_PA_DB:+.2f} dB (team)"), mit(team_jm, "Jammer (team track, J/S 30-35 dB)"),
              "", "## Sensitivity to the assumptions (threshold re-set to 1% false alarms each time)",
              "| Detector | Assumption | Value | Spoofer (dB) | Detected |", "|---|---|---|---|---|"]
    for _, r in sens.iterrows():
        lines.append(f"| {r.detector} | {r.assumption} | {r.value} | {r.power_advantage_db:+.2f} | {fmt(int(r.detected), int(r.trials))} |")
    lines += ["", "## Computation per 2.24 ms block (NumPy, one CPU core; machine-dependent)",
              f"- Detector A: {cost['A']:.0f} us; Detector B: {cost['B']:.0f} us; MVDR: {cost['MVDR']:.0f} us",
              "", f"Run time: {time.time() - t0:.0f} s"]
    open("results/summary.md", "w").write("\n".join(lines) + "\n")
    pd.concat([test.assign(set="benign_test"), team_sp.assign(set="team_spoof"), team_jm.assign(set="team_jam")]).to_csv(
        "results/team_scenarios_trials.csv", index=False)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
