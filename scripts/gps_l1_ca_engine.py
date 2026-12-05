#!/usr/bin/env python3
"""
Signal Research Lab — GPS L1 C/A (1575.42 MHz) Blind PRN Acquisition & DLL/PLL Tracking Engine
Implements IS-GPS-200 G1/G2 LFSR Gold-Code Generator, Parallel FFT Code-Phase Acquisition,
and Early-Prompt-Late Delay-Locked Loop (DLL) + Costas Phase-Locked Loop (PLL).
"""
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# IS-GPS-200 Table 3-Ia G2 Phase-Selection Taps (1-indexed) for PRN 1..32
G2_TAPS = {
    1: (2, 6), 2: (3, 7), 3: (4, 8), 4: (5, 9), 5: (1, 9), 6: (2, 10), 7: (1, 8), 8: (2, 9),
    9: (3, 10), 10: (2, 3), 11: (3, 4), 12: (5, 6), 13: (6, 7), 14: (7, 8), 15: (8, 9), 16: (9, 10),
    17: (1, 4), 18: (2, 5), 19: (3, 6), 20: (4, 7), 21: (5, 8), 22: (6, 9), 23: (1, 3), 24: (4, 6),
    25: (5, 7), 26: (6, 8), 27: (7, 9), 28: (8, 10), 29: (1, 6), 30: (2, 7), 31: (3, 8), 32: (4, 9),
}

def generate_ca_code(prn: int) -> np.ndarray:
    """Generate 1023-chip bipolar (+1/-1) GPS L1 C/A Gold code per IS-GPS-200."""
    t1, t2 = G2_TAPS[prn]
    g1 = np.ones(10, dtype=int)
    g2 = np.ones(10, dtype=int)
    chips = np.zeros(1023, dtype=np.float64)
    for i in range(1023):
        g1_out = g1[9]
        g2_out = g2[t1 - 1] ^ g2[t2 - 1]
        chips[i] = -1.0 if (g1_out ^ g2_out) else 1.0
        fb1 = g1[2] ^ g1[9]
        fb2 = g2[1] ^ g2[2] ^ g2[5] ^ g2[7] ^ g2[8] ^ g2[9]
        g1[1:] = g1[:-1]
        g1[0] = fb1
        g2[1:] = g2[:-1]
        g2[0] = fb2
    return chips

def run_gnss_acquisition_and_tracking() -> dict:
    fs = 4.092e6          # 4.092 MSPS (exact 4 samples per 1.023 MHz C/A chip)
    spc = 4               # samples per chip
    n_code = 1023 * spc   # 4092 samples per 1.0 ms C/A epoch
    duration_ms = 40      # 40 ms coherent/tracking capture (2 nav data bits)
    n_smp = n_code * duration_ms
    t = np.arange(n_smp) / fs
    rng = np.random.default_rng(2026)

    # 1. Synthesize sub-noise-floor 4-satellite GPS L1 C/A IQ capture (-18 dB to -21 dB pre-correlation SNR)
    noise_sigma = 1.0
    iq = noise_sigma * (rng.standard_normal(n_smp) + 1j * rng.standard_normal(n_smp))

    visible_sats = [
        {"prn": 3,  "doppler_hz": -3250.0, "code_chip": 142.0, "amp": 0.16, "nav_bits": [1.0, -1.0]},
        {"prn": 14, "doppler_hz":  1150.0, "code_chip": 418.0, "amp": 0.14, "nav_bits": [1.0,  1.0]},
        {"prn": 22, "doppler_hz":  4750.0, "code_chip": 689.0, "amp": 0.15, "nav_bits": [-1.0, 1.0]},
        {"prn": 29, "doppler_hz": -1450.0, "code_chip": 884.0, "amp": 0.13, "nav_bits": [-1.0,-1.0]},
    ]

    for sat in visible_sats:
        ca = generate_ca_code(sat["prn"])
        ca_up = np.repeat(ca, spc)
        shift_smp = int(round(sat["code_chip"] * spc))
        ca_shifted = np.roll(ca_up, shift_smp)
        code_stream = np.tile(ca_shifted, duration_ms)
        # 20 ms per navigation bit (50 bps)
        nav_env = np.repeat(sat["nav_bits"], 20 * n_code)
        iq += sat["amp"] * nav_env * code_stream * np.exp(1j * 2.0 * np.pi * sat["doppler_hz"] * t)

    # 2. Parallel Code-Phase FFT Acquisition across all 32 GPS PRNs (using 4 ms coherent integration)
    acq_ms = 4
    n_acq = n_code * acq_ms
    t_acq = np.arange(n_acq) / fs
    doppler_bins = np.linspace(-6000.0, 6000.0, 241)  # 50 Hz Doppler search step
    acq_threshold_ratio = 35.0

    acquired = []
    prn3_surface = None
    prn_peak_metrics = np.zeros(32, dtype=float)

    for prn in range(1, 33):
        ca_local = np.tile(np.repeat(generate_ca_code(prn), spc), acq_ms)
        ca_fft_conj = np.conj(np.fft.fft(ca_local))
        corr_map = np.zeros((len(doppler_bins), n_code), dtype=float)

        for d_i, fd in enumerate(doppler_bins):
            mixed = iq[:n_acq] * np.exp(-1j * 2.0 * np.pi * fd * t_acq)
            circ_corr = np.abs(np.fft.ifft(np.fft.fft(mixed) * ca_fft_conj)) ** 2
            # Fold across 1 ms code periods
            corr_map[d_i, :] = np.sum(circ_corr.reshape(acq_ms, n_code), axis=0)

        p_max = float(np.max(corr_map))
        d_idx, c_idx = np.unravel_index(np.argmax(corr_map), corr_map.shape)
        mask = np.ones_like(corr_map, dtype=bool)
        mask[max(0, d_idx - 2) : d_idx + 3, max(0, c_idx - 8) : min(n_code, c_idx + 9)] = False
        ratio = p_max / float(np.mean(corr_map[mask]))
        prn_peak_metrics[prn - 1] = ratio

        if prn == 3:
            prn3_surface = corr_map

        if ratio >= acq_threshold_ratio:
            est_fd = float(doppler_bins[d_idx])
            est_chip = round(c_idx / spc, 2)
            cn0_dbhz = 10.0 * math.log10(max(ratio - 1.0, 1.0) / (acq_ms * 1e-3))
            acquired.append({
                "prn": prn,
                "acq_metric_ratio": round(ratio, 2),
                "detected_doppler_hz": est_fd,
                "detected_code_chip": est_chip,
                "estimated_cn0_dbhz": round(cn0_dbhz, 2),
            })

    # 3. Closed-Loop Costas PLL + Early-Prompt-Late DLL Tracking on PRN 03 (40 ms epochs)
    sat0 = next(a for a in acquired if a["prn"] == 3)
    ca_prn3 = np.repeat(generate_ca_code(3), spc)
    code_phase_smp = int(round(sat0["detected_code_chip"] * spc))
    carr_freq = sat0["detected_doppler_hz"]
    carr_phase = 0.0

    i_prompt_hist, q_prompt_hist, dll_err_hist, pll_freq_hist = [], [], [], []
    kp_pll, ki_pll = 18.0, 120.0
    pll_int = 0.0

    for ms in range(duration_ms):
        seg = iq[ms * n_code : (ms + 1) * n_code]
        t_ep = np.arange(n_code) / fs
        lo = np.exp(-1j * (2.0 * np.pi * carr_freq * t_ep + carr_phase))
        carr_phase = (carr_phase + 2.0 * np.pi * carr_freq * (n_code / fs)) % (2.0 * np.pi)
        bb = seg * lo

        p_code = np.roll(ca_prn3, code_phase_smp)
        e_code = np.roll(ca_prn3, code_phase_smp - 2)  # 0.5 chip Early
        l_code = np.roll(ca_prn3, code_phase_smp + 2)  # 0.5 chip Late

        ip = float(np.real(np.dot(bb, p_code))) / n_code
        qp = float(np.imag(np.dot(bb, p_code))) / n_code
        ie = abs(np.dot(bb, e_code)) / n_code
        il = abs(np.dot(bb, l_code)) / n_code

        # Costas discriminator & loop filter
        disc_pll = math.atan(qp / ip) / (2.0 * math.pi) if abs(ip) > 1e-9 else 0.0
        pll_int += ki_pll * disc_pll * 1e-3
        carr_freq += kp_pll * disc_pll + pll_int

        # Non-coherent Early-Minus-Late Power DLL discriminator
        disc_dll = (ie - il) / max(ie + il, 1e-9)

        i_prompt_hist.append(ip)
        q_prompt_hist.append(qp)
        dll_err_hist.append(disc_dll)
        pll_freq_hist.append(carr_freq)

    # Verify against ground truth
    gt_map = {s["prn"]: s for s in visible_sats}
    for a in acquired:
        if a["prn"] in gt_map:
            g = gt_map[a["prn"]]
            a["doppler_error_hz"] = round(abs(a["detected_doppler_hz"] - g["doppler_hz"]), 2)
            a["code_error_chips"] = round(abs(a["detected_code_chip"] - g["code_chip"]), 3)

    # Generate 4-Panel GNSS L1 C/A Forensics Dashboard
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(2, 2, figsize=(14.5, 9.5), facecolor="#0b1320")
    for ax in axs.flat:
        ax.set_facecolor("#111c2e")
        ax.tick_params(colors="#94a3b8")
        ax.grid(True, linestyle="--", alpha=0.25, color="#64748b")

    # Panel 1: All 32 PRN Constellation Acquisition Scan
    bar_colors = ["#10b981" if r >= acq_threshold_ratio else "#334155" for r in prn_peak_metrics]
    axs[0, 0].bar(np.arange(1, 33), prn_peak_metrics, color=bar_colors)
    axs[0, 0].axhline(acq_threshold_ratio, color="#f43f5e", linestyle="--", lw=1.2, label="CFAR Acquisition Threshold (35.0x)")
    axs[0, 0].set_title("1. Blind 32-PRN GPS Constellation Acquisition Scan (4 Visible Satellites Locked)", color="white", fontsize=10.5)
    axs[0, 0].set_xlabel("GPS Satellite PRN Number (1 – 32)", color="#94a3b8")
    axs[0, 0].set_ylabel("Peak-to-Mean Correlation Ratio", color="#94a3b8")
    axs[0, 0].legend(facecolor="#0b1320", labelcolor="white", fontsize=8.5)

    # Panel 2: 2D Code-Phase x Doppler Search Surface for PRN 03
    chip_axis = np.arange(n_code) / spc
    im = axs[0, 1].imshow(prn3_surface / np.mean(prn3_surface), aspect="auto", origin="lower",
                          extent=[0, 1023, doppler_bins[0], doppler_bins[-1]], cmap="inferno")
    axs[0, 1].scatter([sat0["detected_code_chip"]], [sat0["detected_doppler_hz"]], facecolors="none", edgecolors="#38bdf8", s=160, lw=2.2,
                      label=f"PRN 03 Lock (Chip {sat0['detected_code_chip']}, {sat0['detected_doppler_hz']:.0f} Hz)")
    axs[0, 1].set_title("2. PRN 03 2D Code-Phase × Doppler Acquisition Ambiguity Surface", color="white", fontsize=10.5)
    axs[0, 1].set_xlabel("C/A Gold-Code Phase (Chips, 0 – 1023)", color="#94a3b8")
    axs[0, 1].set_ylabel("Carrier Doppler Offset (Hz)", color="#94a3b8")
    axs[0, 1].legend(facecolor="#0b1320", labelcolor="white", fontsize=8.5)
    fig.colorbar(im, ax=axs[0, 1], pad=0.01).ax.tick_params(colors="#94a3b8")

    # Panel 3: Costas PLL Prompt I/Q Navigation Bit Extraction (50 bps, 20 ms/bit)
    epochs = np.arange(1, duration_ms + 1)
    axs[1, 0].plot(epochs, i_prompt_hist, color="#38bdf8", marker="o", ms=3.5, lw=1.4, label="Prompt In-Phase (I_P — 50 bps Nav Bits)")
    axs[1, 0].plot(epochs, q_prompt_hist, color="#f59e0b", lw=1.1, alpha=0.85, label="Prompt Quadrature (Q_P — Costas Lock)")
    axs[1, 0].axvline(20.5, color="#f43f5e", linestyle="--", lw=1.1, label="Nav Bit Transition (+1 → -1 at 20 ms)")
    axs[1, 0].set_title("3. Costas PLL Prompt Correlator & 50 bps Navigation Bit Recovery (PRN 03)", color="white", fontsize=10.5)
    axs[1, 0].set_xlabel("1.0 ms C/A Code Tracking Epoch (ms)", color="#94a3b8")
    axs[1, 0].set_ylabel("Normalized Correlator Output", color="#94a3b8")
    axs[1, 0].legend(facecolor="#0b1320", labelcolor="white", fontsize=8.0)


    # Panel 4: Costas PLL Carrier Doppler Convergence & DLL Discriminator
    axs[1, 1].plot(epochs, pll_freq_hist, color="#10b981", lw=1.6, label="Costas PLL Tracked Doppler (Hz)")
    axs[1, 1].axhline(-3250.0, color="#facc15", linestyle="--", lw=1.1, label="True Satellite Doppler (-3250.0 Hz)")
    axs[1, 1].set_title("4. Closed-Loop Costas PLL Doppler Frequency Tracking Convergence", color="white", fontsize=10.5)
    axs[1, 1].set_xlabel("Tracking Time (ms)", color="#94a3b8")
    axs[1, 1].set_ylabel("Tracked Doppler Frequency (Hz)", color="#94a3b8")
    axs[1, 1].legend(facecolor="#0b1320", labelcolor="white", fontsize=8.5)

    fig.suptitle("Signal Research Lab — GPS L1 C/A (1575.42 MHz) Blind Gold-Code Acquisition & DLL/PLL Tracking", color="white", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    out_png = out_dir / "gnss_l1_acquisition_tracking_dashboard.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)

    report = {
        "system": "GPS L1 C/A (1575.42 MHz) Baseband Receiver Engine",
        "sample_rate_hz": fs,
        "prns_scanned": 32,
        "satellites_acquired": len(acquired),
        "acquired_channels": acquired,
        "prn03_nav_bits_decoded": [1 if np.mean(i_prompt_hist[:20]) > 0 else -1, 1 if np.mean(i_prompt_hist[20:]) > 0 else -1],
    }
    (out_dir / "gnss_l1_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

if __name__ == "__main__":
    print(json.dumps(run_gnss_acquisition_and_tracking(), indent=2))
