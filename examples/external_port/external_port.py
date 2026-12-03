import jax
import jax.numpy as jnp

import spicex

# switch on for double precision
jax.config.update("jax_enable_x64", True)

"""
An RC step response whose capacitor is an external model.

A 1 V source charges a capacitor through a 1 kΩ resistor, as in
examples/rc_step_response, but the capacitor is not a spicex element. It is a
model stepped alongside the circuit, which states its port each step as
V = V_th + Z I. A capacitor under backward Euler says V_new = V_old + (dt/C) I,
so Z = dt/C and V_th = V_old. A field solver couples to a circuit the same way,
with its own Z and V_th. The run is checked against the same circuit with a
spicex capacitor, and against the analytic charging curve.

Philip Mocz (2026)

Usage:
  python external_port.py
"""

R = 1e3  # resistance (Ω)
C = 1e-6  # capacitance (F)
V_S = 1.0  # source voltage (V)
t_end = 5e-3  # 5 ms = 5τ
dt = 0.01e-3  # 0.01 ms ==> 500 steps


def main():
    circuit = spicex.Circuit(n_nodes=3)
    circuit.add_voltage_source(0, 1, V_S)  # 1 V source: GND → node 1
    circuit.add_resistor(1, 2, R)  # 1 kΩ: node 1 → node 2
    circuit.add_external_port(0, 2)  # the external capacitor: node 2 → GND

    def step(carry, t):
        v_prev, v_cap = carry
        z = jnp.array([[dt / C]])  # backward Euler capacitor: V = V_old + (dt/C) I
        v_all, _, _, _, i_ext = circuit.transient_step(
            v_prev, jnp.zeros(0), dt, t=t, ext_values=(z, jnp.array([v_cap]))
        )
        v_cap = v_cap + (dt / C) * i_ext[0]  # the external model takes its step
        return (v_all, v_cap), (v_all[2], i_ext[0])

    t = jnp.arange(1, round(t_end / dt) + 1) * dt
    _, (v_ext, _) = jax.lax.scan(step, (jnp.zeros(3), 0.0), t)

    reference = spicex.Circuit(n_nodes=3)
    reference.add_voltage_source(0, 1, V_S)
    reference.add_resistor(1, 2, R)
    reference.add_capacitor(2, 0, C)
    _, v_ref, _, _, _ = reference.solve_transient(t_end=t_end, dt=dt)

    tau = R * C
    v_analytic = V_S * (1.0 - jnp.exp(-t / tau))

    print(
        f"{'t (ms)':>8}  {'external (V)':>12}  {'spicex C (V)':>12}  {'analytic (V)':>12}"
    )
    for k in range(0, len(t), 50):
        print(
            f"  {float(t[k]) * 1e3:6.2f}  {float(v_ext[k]):12.6f}  "
            f"{float(v_ref[k, 2]):12.6f}  {float(v_analytic[k]):12.6f}"
        )

    return t, v_ext, v_ref[:, 2], v_analytic


if __name__ == "__main__":
    main()
