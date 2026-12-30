"""Write a 50%-error set in beta, tau_f and U only; nu, kd, jac_scale at truth.

    python QG/models/make_perturbed_btu.py [up|down|mixed]

tau_f is the Ekman drag rate. Scaling beta, tau_f and U by a common factor keeps
xi = beta/(kd^2 U) and tau_f/U at truth, so the model is an approximate time
rescaling of truth (KE ~ a^2 x truth). Sets that change xi are refused unless
--force is given. Writes QG/models/phillips_qg_perturbed_btu50_<set>.pt.
"""
import os
import sys
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
from torchEnKF.da_methods_QG import load_qg_params

SETS = {                       # (beta, tau_f, U) multipliers
    "up":    ((1.5, 1.5, 1.5), "phillips_qg_perturbed_btu50_up.pt"),
    "down":  ((0.5, 0.5, 0.5), "phillips_qg_perturbed_btu50_down.pt"),
    "mixed": ((0.5, 1.5, 1.5), "phillips_qg_perturbed_btu50.pt"),
}
TRUE = "QG/models/phillips_qg_true_params.pt"
G8_MAX = 1.6306e5              # max(k^8+l^8), 96 x 48
ODE_STEP, NU_MAX_FRAC = 0.005, 0.5
XI_TOL = 1e-6                  # similarity tolerance; --force overrides

key = (sys.argv[1] if len(sys.argv) > 1 else "up").lower()
if key not in SETS:
    sys.exit(f"unknown set '{key}'; choose from {', '.join(SETS)}")
(fb, ft, fu), out_name = SETS[key]
OUT = f"QG/models/{out_name}"
FACTORS = {"beta": fb, "tau_f": ft, "U": fu}

true = load_qg_params(TRUE)
vals = {k: v * FACTORS.get(k, 1.0) for k, v in true.items()}

print(f"set '{key}':  beta x{fb}, tau_f x{ft}, U x{fu}\n")
print(f"{'param':>10} {'true':>13} {'perturbed':>13} {'error':>9}")
for k in true:
    print(f"{k:>10} {true[k]:13.6g} {vals[k]:13.6g} "
          f"{100*(vals[k]-true[k])/true[k]:+8.2f}%")
per_coeff = {k: abs(vals[k]-true[k])/abs(true[k]) for k in true}
print(f"\nrelative MAE over all six      {100*sum(per_coeff.values())/len(per_coeff):.2f}%")
print(f"relative MAE over beta,tau_f,U {100*sum(per_coeff[k] for k in FACTORS)/len(FACTORS):.2f}%")

xi = vals["beta"] / (vals["kd"] ** 2 * vals["U"])
xi_t = true["beta"] / (true["kd"] ** 2 * true["U"])
drag, drag_t = vals["tau_f"] / vals["U"], true["tau_f"] / true["U"]
Q1y = vals["beta"] + vals["kd"] ** 2 * vals["U"]
Q2y = vals["beta"] - vals["kd"] ** 2 * vals["U"]

print(f"\nsupercriticality  xi = beta/(kd^2 U) = {xi:.4f}  (truth {xi_t:.4f})")
print(f"                  Q1y {Q1y:+.4f}  Q2y {Q2y:+.4f}")
if Q1y * Q2y >= 0:
    sys.exit("REFUSING TO WRITE: Q1y and Q2y share a sign -- baroclinically "
             "stable, the model decays to rest.")
print("                  opposite signs -> baroclinically unstable, OK")
print(f"nondimensional drag  tau_f/U = {drag:.4f}  (truth {drag_t:.4f})")

similar = abs(xi - xi_t) < XI_TOL and abs(drag - drag_t) < XI_TOL
ke_ratio = (vals["U"] / true["U"]) ** 2 if similar else None
if similar:
    print(f"\ndynamic similarity  xi and tau_f/U BOTH at truth -> the model is a "
          f"time rescaling of\n                    truth; predicted KE ratio "
          f"~{ke_ratio:.2f}x (truth's 96x48 KE is ~18, so ~{ke_ratio*18:.0f})")
else:
    msg = (f"REFUSING TO WRITE: xi = {xi:.4f} against truth's {xi_t:.4f}. This "
           f"set is not dynamically similar to truth and its free run may not "
           f"equilibrate. Re-run with --force if that is intended.")
    if "--force" not in sys.argv:
        sys.exit(msg)
    print("\nWARNING: " + msg.replace("REFUSING TO WRITE", "NOT similar"))

limit = 2.78 / (vals["nu"] * G8_MAX)
print(f"hyperviscous      limit dt {limit:.5f}, --ode_step {ODE_STEP} is "
      f"{ODE_STEP/limit:.2f} of it (threshold {NU_MAX_FRAC})")
if ODE_STEP > NU_MAX_FRAC * limit:
    sys.exit("REFUSING TO WRITE: --ode_step is past the hyperviscous threshold.")
print("                  OK, and nu is not learned here so it cannot drift")

torch.save(dict(
    values=vals, names=list(true.keys()), true=true, factors=FACTORS,
    forcing="phillips", grid=dict(Ny=96, Nx=48, Lx=46.0, Ly=68.0),
    per_coeff_error=per_coeff, pct_error=0.5,
    realized_mae=float(sum(per_coeff.values())/len(per_coeff)),
    xi=xi, xi_true=xi_t, drag=drag, predicted_ke_ratio=ke_ratio,
    note=(f"50% error in beta, tau_f (Ekman drag rate r) and U only; nu, kd and "
          f"jac_scale at TRUTH. Set '{key}': all three x{fu}. xi = {xi:.4f} "
          f"against truth's {xi_t:.4f}. Built by make_perturbed_btu.py.")), OUT)
print(f"\nwrote {OUT}")
