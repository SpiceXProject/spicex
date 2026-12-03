# External Port

Philip Mocz (2026)

An RC step response whose capacitor is an external model, stepped together with
the circuit through an external port


## Circuit

```
 n1+-----[ R=1kΩ ]-----+n2
   |                   |
 [ V=1V ]          [ external ]
   |               [  model   ]
   |                   |
 n0+-------------------+
```


## Usage

```console
python external_port.py
```


## Coupling

`add_external_port(node_neg, node_pos)` adds a port that another model closes.
Each `transient_step(..., ext_values=(Z, V_th))` takes the port relation the
model states for the end of the step,

V = V_th + Z I

with I the current leaving node_pos into the model, and solves it together with
the circuit, as a Norton equivalent (conductance Z⁻¹, current Z⁻¹ V_th). Several
ports may be coupled through a full Z matrix. This is the form one implicit step
of a linear model takes, such as a Maxwell solver driven through its ports, so
the coupling needs no iteration, and it is differentiable.

Here the model is a capacitor under backward Euler, V_new = V_old + (dt/C) I, so
Z = dt/C and V_th = V_old. It reproduces the same circuit with a spicex
capacitor to rounding, and the analytic curve V_C(t) = 1 − exp(−t / RC) to the
time step's accuracy.
