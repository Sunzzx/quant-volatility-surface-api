"""
Unit Test & Conformance Suite for Quant Volatility Surface & Greeks API.
Validates analytical Greeks vs finite differences, put-call parity, IV inversion.
"""

from __future__ import annotations

import math
import time

from engine.greeks import calculate_all_greeks, calculate_black_scholes_price
from engine.implied_vol import solve_implied_volatility
from engine.heston import heston_price_call, calculate_heston_surface


def test_black_scholes_pricing():
    # Benchmark: S=100, K=100, T=1, r=0.05, sigma=0.2 → call ≈ 10.4506
    call = calculate_black_scholes_price(100.0, 100.0, 1.0, 0.05, 0.0, 0.20, "call")
    assert abs(call - 10.4506) < 0.01, f"Expected ~10.45, got {call}"


def test_greeks_finite_difference_accuracy():
    S, K, T, r, q, sigma = 100.0, 100.0, 1.0, 0.05, 0.0, 0.20
    greeks = calculate_all_greeks(S, K, T, r, q, sigma, "call")

    analytical_delta = greeks["delta"]
    analytical_gamma = greeks["gamma"]
    analytical_vega = greeks["vega_raw"]

    h = 0.001
    p_up = calculate_black_scholes_price(S + h, K, T, r, q, sigma, "call")
    p_dn = calculate_black_scholes_price(S - h, K, T, r, q, sigma, "call")
    p_mid = calculate_black_scholes_price(S, K, T, r, q, sigma, "call")

    fd_delta = (p_up - p_dn) / (2.0 * h)
    fd_gamma = (p_up - 2.0 * p_mid + p_dn) / (h * h)

    assert abs(analytical_delta - fd_delta) < 1e-4
    assert abs(analytical_gamma - fd_gamma) < 1e-4

    h_vol = 0.0001
    p_vol_up = calculate_black_scholes_price(S, K, T, r, q, sigma + h_vol, "call")
    p_vol_dn = calculate_black_scholes_price(S, K, T, r, q, sigma - h_vol, "call")
    fd_vega = (p_vol_up - p_vol_dn) / (2.0 * h_vol)

    assert abs(analytical_vega - fd_vega) < 1e-3


def test_put_call_parity():
    """C - P = S e^{-qT} - K e^{-rT} (European, continuous dividends)."""
    cases = [
        (100.0, 100.0, 1.0, 0.05, 0.0, 0.20),
        (100.0, 90.0, 0.5, 0.03, 0.01, 0.25),
        (150.0, 140.0, 2.0, 0.01, 0.02, 0.15),
        (80.0, 100.0, 0.25, 0.04, 0.0, 0.40),
    ]
    for S, K, T, r, q, sigma in cases:
        c = calculate_black_scholes_price(S, K, T, r, q, sigma, "call")
        p = calculate_black_scholes_price(S, K, T, r, q, sigma, "put")
        forward = S * math.exp(-q * T) - K * math.exp(-r * T)
        assert abs((c - p) - forward) < 1e-8, f"parity fail for {(S, K, T, r, q, sigma)}"


def test_put_delta_call_delta_relation():
    """Δ_call - Δ_put = e^{-qT}."""
    S, K, T, r, q, sigma = 100.0, 105.0, 0.75, 0.04, 0.01, 0.22
    dc = calculate_all_greeks(S, K, T, r, q, sigma, "call")["delta"]
    dp = calculate_all_greeks(S, K, T, r, q, sigma, "put")["delta"]
    assert abs((dc - dp) - math.exp(-q * T)) < 1e-5


def test_implied_volatility_inversion():
    S, K, T, r, q = 100.0, 105.0, 0.5, 0.04, 0.0
    true_sigma = 0.285
    market_price = calculate_black_scholes_price(S, K, T, r, q, true_sigma, "call")

    res = solve_implied_volatility(market_price, S, K, T, r, q, "call")
    assert res.get("converged") is True
    assert abs(res["implied_volatility"] - true_sigma) < 1e-4


def test_implied_vol_rejects_below_intrinsic():
    # Deep ITM call with price below discounted intrinsic must error
    S, K, T, r, q = 120.0, 100.0, 1.0, 0.05, 0.0
    intrinsic = S * math.exp(-q * T) - K * math.exp(-r * T)
    res = solve_implied_volatility(intrinsic - 1.0, S, K, T, r, q, "call")
    assert res.get("implied_volatility") is None
    assert "error" in res


def test_heston_stochastic_volatility():
    price = heston_price_call(100.0, 100.0, 1.0, 0.05, 0.04, 2.0, 0.04, 0.3, -0.7)
    assert price > 0.0
    assert 2.0 < price < 20.0, f"Unreasonable Heston price: {price}"

    surface = calculate_heston_surface(
        100.0, [90.0, 100.0, 110.0], [0.5, 1.0], 0.05, 0.04, 2.0, 0.04, 0.3, -0.7
    )
    assert len(surface["surface"]) == 2
    assert len(surface["surface"][0]["quotes"]) == 3


def test_expiry_intrinsic_payoff():
    call = calculate_black_scholes_price(110.0, 100.0, 0.0, 0.05, 0.0, 0.2, "call")
    put = calculate_black_scholes_price(90.0, 100.0, 0.0, 0.05, 0.0, 0.2, "put")
    assert abs(call - 10.0) < 1e-12
    assert abs(put - 10.0) < 1e-12


def test_greeks_benchmark_throughput():
    """Soft performance guard: 5k full-Greek evals should finish under 1.5s."""
    n = 5000
    t0 = time.perf_counter()
    for i in range(n):
        calculate_all_greeks(100.0 + (i % 50) * 0.1, 100.0, 1.0, 0.05, 0.0, 0.2, "call")
    elapsed = time.perf_counter() - t0
    rate = n / elapsed
    assert elapsed < 1.5, f"too slow: {elapsed:.3f}s for {n} greeks ({rate:.0f}/s)"
    assert rate > 3000, f"throughput regression: {rate:.0f} greeks/s"
