# How Smartphone Batteries Age: A Multi-Time-Scale Modeling Framework

**COMAP Mathematical Contest in Modeling (MCM) 2026 — Problem A**
**Team 2606239**

## Overview

This project develops a unified, data-driven modeling framework describing smartphone battery behavior across multiple time scales. The model integrates power consumption, state-of-charge (SOC) dynamics, thermal effects, and long-term battery aging into a single, physically interpretable system compatible with publicly available data (DXOMARK battery benchmarks).

## Model Structure

The framework couples four subsystems into a closed-loop, multi-time-scale system:

1. **Scenario-Based Power Consumption Model** — Aggregates screen, CPU, network, and background power draw into a low-dimensional, device-agnostic usage intensity index (light/moderate/intense), calibrated against DXOMARK measurements.
2. **State-of-Charge (SOC) Dynamics** — An energy balance ODE incorporating temperature-dependent effective capacity and a fitted open-circuit voltage (OCV) model, validated via time-to-empty predictions across a range of ambient temperatures.
3. **Thermal Dynamics** — A first-order heat balance equation coupling power consumption and battery temperature, with heat generation and dissipation coefficients estimated directly from discharge data.
4. **Battery Aging Model** — A slow-time-scale degradation law driven by charge throughput and thermal stress, formulated as a coupled ODE system with the fast SOC-thermal subsystem via time-scale separation (τ = εt).

## Key Contributions

- Constructed a parsimonious, empirically-grounded power model from DXOMARK data, showing power consumption scales predictably with a discrete usage intensity index (R² fit: P = 0.055 + 0.130·I)
- Achieved consistently low SOC prediction RMSE and accurate time-to-empty estimates across temperature scenarios (5°C to 45°C)
- Designed a multi-time-scale coupling architecture separating fast operational dynamics (seconds to hours) from slow aging dynamics (weeks to months)
- Built an observable aging proxy from usage statistics in the absence of direct state-of-health labels, validated through trend analysis, correlation studies, and a 3-variant ablation study
- Identified and characterized a fundamental data identifiability limitation: calendar age and capacity-based proxies show near-zero correlation (Pearson ≈ 0.003, R² < 0.001) with the proposed aging score, demonstrating that cross-sectional data alone cannot fully validate degradation models — a result confirmed to be a data limitation rather than a model failure through structural stability under ablation

## Technical Stack

- **Language:** Python
- **Libraries:** SciPy, NumPy, Pandas, Matplotlib
- **Methods:** Coupled ODE systems, nonlinear least-squares calibration, regression diagnostics (Pearson/Spearman correlation, R², MAE), ablation analysis, sensitivity analysis
- **Data:** DXOMARK smartphone battery benchmark data

## Repository Structure
