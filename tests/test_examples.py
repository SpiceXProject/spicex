import jax.numpy as jnp

from spicex.utils import run_example_main

rel_tol = 1e-8


def test_current_source_with_resistor():
    # 1 mA current source into node 1, 1 kΩ to ground: V(node_1) = 1 mA * 1 kΩ = 1 V
    v_nodes, i_vsrc = run_example_main(
        "examples/current_source_with_resistor/current_source_with_resistor.py"
    )
    assert jnp.allclose(v_nodes, jnp.array([0.0, 1.0]), rtol=rel_tol)
    assert i_vsrc.shape == (0,)


def test_maximum_power_transfer():
    # V_s=10V, R_s=1kΩ: optimal R_L = R_s = 1kΩ, P_max = V_s^2/(4*R_s) = 25 mW
    R_L_opt, P_opt = run_example_main(
        "examples/maximum_power_transfer/maximum_power_transfer.py"
    )
    assert jnp.isclose(R_L_opt, jnp.array(1e3), rtol=1e-3)
    assert jnp.isclose(P_opt, jnp.array(10.0**2 / (4.0 * 1e3)), rtol=1e-3)


def test_resistors_in_parallel():
    # 5 V source, 1 kΩ ‖ 2 kΩ = 2/3 kΩ: V = [0, 5] V, I = 5 / (2000/3) = 3/400 A
    v_nodes, i_vsrc = run_example_main(
        "examples/resistors_in_parallel/resistors_in_parallel.py"
    )
    assert jnp.allclose(v_nodes, jnp.array([0.0, 5.0]), rtol=rel_tol)
    assert jnp.allclose(i_vsrc, jnp.array([3.0 / 400.0]), rtol=rel_tol)


def test_resistors_in_series():
    # 5 V source, 1 kΩ + 2 kΩ in series: V = [0, 5, 10/3] V, I = 5/3000 A
    v_nodes, i_vsrc = run_example_main(
        "examples/resistors_in_series/resistors_in_series.py"
    )
    assert jnp.allclose(v_nodes, jnp.array([0.0, 5.0, 10.0 / 3.0]), rtol=rel_tol)
    assert jnp.allclose(i_vsrc, jnp.array([5.0 / 3000.0]), rtol=rel_tol)


def test_capacitor_with_resistor():
    # 5 V source, 1 kΩ and 10 µF in parallel: C open in DC, I_src = 5 mA, I_cap = 0
    v_nodes, i_vsrc, i_capacitor = run_example_main(
        "examples/capacitor_with_resistor/capacitor_with_resistor.py"
    )
    assert jnp.allclose(v_nodes, jnp.array([0.0, 5.0]), rtol=rel_tol)
    assert jnp.allclose(i_vsrc, jnp.array([5e-3]), rtol=rel_tol)
    assert jnp.allclose(i_capacitor, jnp.array([0.0]), rtol=rel_tol)


def test_inductor_with_resistor():
    # 5 V source, 10 mH inductor (short in DC), 1 kΩ: V(n2)=5 V, I=5 mA
    v_nodes, i_vsrc, i_inductor = run_example_main(
        "examples/inductor_with_resistor/inductor_with_resistor.py"
    )
    assert jnp.allclose(v_nodes, jnp.array([0.0, 5.0, 5.0]), rtol=rel_tol)
    assert jnp.allclose(i_vsrc, jnp.array([5e-3]), rtol=rel_tol)
    assert jnp.allclose(i_inductor, jnp.array([5e-3]), rtol=rel_tol)


def test_rc_step_response():
    # 1 V source, R=1kΩ, C=1µF: τ=1ms, V_C(t)=1−exp(−t/τ), simulate 5ms with dt=0.01ms
    t, v_nodes, *_ = run_example_main("examples/rc_step_response/rc_step_response.py")
    tau = 1e-3
    v_analytic = 1.0 * (1.0 - jnp.exp(-t / tau))
    assert jnp.allclose(v_nodes[:, 2], v_analytic, rtol=1e-2)
    assert float(v_nodes[-1, 2]) > 0.99


def test_rlc_series():
    # R=2Ω, L=10mH, C=100µF: ω₀=1000 rad/s, ζ=0.1 (underdamped), simulate 50ms
    _t, v_nodes, _i_vsrc, i_inductor, i_capacitor = run_example_main(
        "examples/rlc_series/rlc_series.py"
    )
    assert v_nodes.shape == (5000, 4)
    assert i_inductor.shape == (5000, 1)
    assert i_capacitor.shape == (5000, 1)
    # Underdamped: V_C must overshoot the 1 V source (analytic peak ≈ 1.73 V)
    assert float(jnp.max(v_nodes[:, 3])) > 1.5
    # Settled near V_S at t_end = 50 ms = 5τ (envelope decayed to e^-5 ≈ 0.7%)
    assert abs(float(v_nodes[-1, 3]) - 1.0) < 0.05


def test_resistor_sweep():
    R_L_values, powers = run_example_main("examples/resistor_sweep/resistor_sweep.py")
    V_S = 10.0
    R_S = 1e3

    def analytical_power(R_L):
        return V_S**2 * R_L / (R_S + R_L) ** 2

    expected = analytical_power(R_L_values)
    assert jnp.allclose(powers, expected, rtol=rel_tol)
    # Peak should be near R_L = R_S = 1 kΩ
    idx_peak = int(jnp.argmax(powers))
    assert 0.95 * R_S <= float(R_L_values[idx_peak]) <= 1.05 * R_S


def test_pfn_optimize():
    # PFN optimization: 5-section LC, equal inductors -> optimized, I_target=800 A
    t, i_before, i_after = run_example_main("examples/pfn_optimize/pfn_optimize.py")

    L_total = 33.4e-6
    C_section = 390e-6
    C_total = 5 * C_section
    T_pulse = 2.0 * float(jnp.sqrt(jnp.array(L_total * C_total)))
    mask = (t >= 0.15 * T_pulse) & (t <= 0.85 * T_pulse)

    # Peak current in a physically reasonable range (equal-L case overshoots more)
    assert 750.0 <= float(jnp.max(i_before)) <= 950.0
    assert 750.0 <= float(jnp.max(i_after)) <= 870.0

    def flatness_pct(i_load):
        i_flat = i_load[mask]
        i_mean = float(jnp.mean(i_flat))
        return float(100.0 * jnp.max(jnp.abs(i_flat - i_mean)) / i_mean)

    flat_before = flatness_pct(i_before)
    flat_after = flatness_pct(i_after)

    # Optimization must improve flatness
    assert flat_after < flat_before
    # Optimized flatness should be within ±5% of I_target
    assert flat_after < 5.0


def test_philbrick_1956():
    # Three-R three-C network
    freq, v_probe = run_example_main("examples/philbrick_1956/philbrick_1956.py")
    gain = jnp.abs(v_probe)

    assert float(gain[0]) < 0.01  # ~0 at 1 mHz
    assert jnp.isclose(gain[-1], 1.0, rtol=1e-2)  # ~1 at 1 kHz

    peak_idx = int(jnp.argmax(gain))
    assert 1.1 <= float(gain[peak_idx]) <= 1.25
    assert 2.0 <= float(freq[peak_idx]) <= 10.0


def test_pfn_type_b():
    # PFN Type B: 5-section LC ladder into R_load=100mΩ, I_target=800 A
    t, _v_nodes, i_load = run_example_main("examples/pfn_type_b/pfn_type_b.py")

    # Peak load current should be near 800 A
    i_peak = float(jnp.max(i_load))
    assert 750.0 <= i_peak <= 850.0

    # Flat-top (15%--85% of T_pulse) mean current near target
    L_total = 6.6e-6 + 5.4e-6 + 5.6e-6 + 6.5e-6 + 9.3e-6
    C_total = 250e-6 + 250e-6 + 300e-6 + 350e-6 + 800e-6
    T_pulse = 2.0 * float(jnp.sqrt(jnp.array(L_total * C_total)))
    mask = (t >= 0.15 * T_pulse) & (t <= 0.85 * T_pulse)
    i_mean = float(jnp.mean(i_load[mask]))
    assert 750.0 <= i_mean <= 850.0

    # Flatness within ±10%
    flat_pct = float(100.0 * jnp.max(jnp.abs(i_load[mask] - i_mean)) / i_mean)
    assert flat_pct < 10.0


def test_z_pinch_snowplow():
    # Marx generator + 0D snowplow load coupled through a variable inductor
    results = run_example_main("examples/z_pinch_snowplow/z_pinch_snowplow.py")
    m = results["metrics"]

    # Reference: scipy DOP853 at rtol=1e-12 gives t_pinch = 118.321 ns,
    # I_peak = 789.20 kA, I(t_pinch) = 564.64 kA
    assert abs(m["t_pinch"] - 118.321e-9) < 0.05e-9
    assert abs(m["I_peak"] - 789.20e3) / 789.20e3 < 1e-3
    assert abs(m["I_pinch"] - 564.64e3) / 564.64e3 < 2e-3

    # Energy released by the capacitor = magnetic + resistive + work on load
    assert abs(m["energy_error"]) < 2e-3
    # Snowplow sweep-up is inelastic: kinetic energy < work on the load
    assert 0.5 * m["E_load"] < m["E_kin"] < m["E_load"]

    # Shortcuts: fixed-L overestimates the peak; no dL/dt feedback implodes early
    assert float(results["fixed"]["I"].max()) > 1.03 * m["I_peak"]
    assert results["t_pinch_oneway"] < m["t_pinch"] - 2e-9

    # First-order convergence in dt
    assert results["convergence"]["dt_pinch"] < 0.02e-9
    assert results["convergence"]["dI_peak"] < 1e-3

    # Gradients (checked against central finite differences): higher voltage
    # implodes earlier, heavier load or more line inductance implodes later
    g = results["grads"]
    assert abs(g["v_charge"] - (-1.7107e-12)) / 1.7107e-12 < 1e-3
    assert abs(g["m_liner"] - 1.5886e-2) / 1.5886e-2 < 1e-3
    assert abs(g["l_line"] - 1.7193) / 1.7193 < 1e-3


def test_charged_line_pulser():
    # Charged line (Z0 = 5 Ω, tau = 50 ns, V0 = 100 kV) switched into R
    results = run_example_main("examples/charged_line_pulser/charged_line_pulser.py")

    # Mid-plateau load voltage matches the bounce diagram
    for rows in results["plateaus"].values():
        for v_sim, v_ideal in rows:
            assert abs(v_sim - v_ideal) < 1e-6 * 100e3
    assert abs(results["plateaus"][5.0][0][0] - 49.975e3) < 1.0
    assert abs(results["plateaus"][2.0][1][0] - (-12.207e3)) < 1.0

    # The optimal first-pulse load is the matched load (within the switch's
    # rise-time effect), and it takes nearly all the stored energy
    assert abs(results["r_opt"] - 5.0) < 0.02
    assert results["e_opt"] > 0.99 * results["stored"]


def test_external_port():
    # A capacitor as an external model matches a spicex capacitor exactly, and
    # the analytic RC charging curve to backward Euler's accuracy
    _, v_ext, v_ref, v_analytic = run_example_main(
        "examples/external_port/external_port.py"
    )
    assert jnp.allclose(v_ext, v_ref, rtol=1e-10, atol=1e-12)
    assert jnp.allclose(v_ext, v_analytic, atol=5e-3)
