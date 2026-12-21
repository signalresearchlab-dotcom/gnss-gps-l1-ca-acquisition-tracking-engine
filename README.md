# GPS L1 C/A (1575.42 MHz) Blind Gold-Code Acquisition & DLL/PLL Tracking Engine

An industrial-grade **GNSS Baseband DSP Receiver Engine** in **Python & NumPy** implementing the **IS-GPS-200 G1/G2 LFSR Gold-Code Generator**, **Parallel FFT 2D Code-Phase × Doppler Acquisition**, and closed-loop **Early-Prompt-Late Delay-Locked Loop (`DLL`) + Costas Phase-Locked Loop (`PLL`)** carrier tracking.

## GNSS L1 C/A Acquisition & Tracking Dashboard
![GNSS L1 Dashboard](results/gnss_l1_acquisition_tracking_dashboard.png)

## Verified Receiver Benchmarks (`4.092 MSPS` Complex Baseband)
* **32-PRN Constellation Search (`4 ms` Coherent Integration):** Acquires all 4 sub-noise-floor satellites (`PRN 03`, `PRN 14`, `PRN 22`, `PRN 29` at `116x–196x` correlation ratios) with **zero false alarms**.
* **Zero-Error Code & Doppler Lock:** Achieves **`0.0 Hz` Doppler error** and **`0.00 chip` C/A code-phase error** across all tracked channels, demodulating `50 bps` navigation data bits (`[+1, -1]`) via closed-loop Costas PLL.

---

## Author & License

- **Author:** Shahnawaz Khurram — Principal RF & DSP Engineer
- **Organization:** [Signal Research Lab](https://github.com/signalresearchlab-dotcom)
- **License:** MIT License (`Copyright (c) 2026 Shahnawaz Khurram — Signal Research Lab`)

## Consulting, Custom R&D & Collaboration

![Signal Research Lab — Consulting & Collaboration](https://raw.githubusercontent.com/signalresearchlab-dotcom/gnss-gps-l1-ca-acquisition-tracking-engine/main/SIGNAL_RESEARCH_LAB_SERVICES.png)
