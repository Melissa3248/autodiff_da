"""Write N additional ~50%-error sets in beta, tau_f and U; nu, kd, jac_scale at truth.

    python QG/models/make_perturbed_multi.py [--n 9] [--seed 20260830] [--dry_run]

Initial models theta0 = theta*(1 + s*eps), eps ~ N(0.5, 0.05^2) per coefficient,
with the sign s shared by all three so xi = beta/(kd^2 U) and tau_f/U stay near
truth. Draws are screened (baroclinic instability Q1y*Q2y < 0, xi and tau_f/U
within XI_TOL_REL, hyperviscous step limit) and redrawn on failure.
Writes QG/models/phillips_qg_perturbed_btu50_r<i>.pt. AD-3DVar runs also need
a matching --c0_snaps climatology (submit_c0_jobs.py).
"""
import argparse
import os

import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "..", ".."))
TRUE = os.path.join(REPO, "QG", "models", "phillips_qg_true_params.pt")
OUT_FMT = os.path.join(REPO, "QG", "models", "phillips_qg_perturbed_btu50_r{:d}.pt")

PERTURBED = ("beta", "tau_f", "U")   # the coefficients --learn is given
ERR_MEAN, ERR_SD = 0.50, 0.05        # relative error magnitude per coefficient
XI_TOL_REL = 0.35                    # guard band on xi and tau_f/U, as |log ratio|
G8_MAX = 1.6306e5                    # max(k^8 + l^8) on the 96 x 48 grid
ODE_STEP, NU_MAX_FRAC = 0.005, 0.5
MAX_TRIES = 100


def load_true(path):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    return {str(k): float(v) for k, v in blob["values"].items()}


def screen(vals, true):
    """(ok, xi, drag, reason)."""
    import math
    xi = vals["beta"] / (vals["kd"] ** 2 * vals["U"])
    xi_t = true["beta"] / (true["kd"] ** 2 * true["U"])
    drag, drag_t = vals["tau_f"] / vals["U"], true["tau_f"] / true["U"]

    q1 = vals["beta"] + vals["kd"] ** 2 * vals["U"]
    q2 = vals["beta"] - vals["kd"] ** 2 * vals["U"]
    if q1 * q2 >= 0:
        return False, xi, drag, "baroclinically stable (Q1y, Q2y share a sign)"
    if abs(math.log(xi / xi_t)) > XI_TOL_REL:
        return False, xi, drag, f"xi {xi:.4f} too far from {xi_t:.4f}"
    if abs(math.log(drag / drag_t)) > XI_TOL_REL:
        return False, xi, drag, f"tau_f/U {drag:.4f} too far from {drag_t:.4f}"
    limit = 2.78 / (vals["nu"] * G8_MAX)
    if ODE_STEP > NU_MAX_FRAC * limit:
        return False, xi, drag, "past the hyperviscous step threshold"
    return True, xi, drag, ""


def draw(gen, sign, true):
    """One candidate set: shared sign, per-coefficient magnitude ~ N(0.5, 0.05^2)."""
    e = {k: float(torch.normal(torch.tensor(ERR_MEAN), torch.tensor(ERR_SD),
                               generator=gen)) for k in PERTURBED}
    factors = {k: 1.0 + sign * e[k] for k in PERTURBED}
    vals = {k: v * factors.get(k, 1.0) for k, v in true.items()}
    return factors, vals


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=9, help="how many sets to write")
    ap.add_argument("--seed", type=int, default=20260830)
    ap.add_argument("--dry_run", action="store_true",
                    help="draw and screen everything, print the table, write nothing")
    ap.add_argument("--overwrite", action="store_true",
                    help="allow replacing an existing phillips_qg_perturbed_btu50_r*.pt")
    args = ap.parse_args()

    true = load_true(TRUE)
    xi_t = true["beta"] / (true["kd"] ** 2 * true["U"])
    drag_t = true["tau_f"] / true["U"]
    print(f"truth   beta {true['beta']:.6g}  tau_f {true['tau_f']:.6g}  "
          f"U {true['U']:.6g}   xi {xi_t:.4f}  tau_f/U {drag_t:.4f}\n")

    # alternate signs: ceil(n/2) up, floor(n/2) down
    signs = [1.0 if i % 2 == 0 else -1.0 for i in range(args.n)]

    gen = torch.Generator().manual_seed(args.seed)
    rows, rejected = [], 0
    for i, sign in enumerate(signs, start=1):
        for _ in range(MAX_TRIES):
            factors, vals = draw(gen, sign, true)
            ok, xi, drag, why = screen(vals, true)
            if ok:
                break
            rejected += 1
        else:
            raise SystemExit(f"set r{i}: {MAX_TRIES} draws all rejected ({why})")
        per_coeff = {k: abs(vals[k] - true[k]) / abs(true[k]) for k in true}
        rows.append(dict(i=i, sign=sign, factors=factors, vals=vals, xi=xi,
                         drag=drag, per_coeff=per_coeff,
                         mae3=sum(per_coeff[k] for k in PERTURBED) / len(PERTURBED),
                         mae6=sum(per_coeff.values()) / len(per_coeff),
                         ke=(vals["U"] / true["U"]) ** 2))

    hdr = (f"{'set':>4} {'dir':>4} {'beta':>19} {'tau_f':>19} {'U':>19} "
           f"{'MAE3':>6} {'MAE6':>6} {'xi':>7} {'tau_f/U':>8} {'KE~':>6}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        c = []
        for k in PERTURBED:
            pct = 100 * (r["vals"][k] - true[k]) / true[k]
            c.append(f"{r['vals'][k]:.5f} ({pct:+6.1f}%)")
        print(f"r{r['i']:<3d} {'up' if r['sign'] > 0 else 'down':>4} "
              + " ".join(f"{x:>19}" for x in c)
              + f" {r['mae3']:>6.4f} {r['mae6']:>6.4f} {r['xi']:>7.4f} "
                f"{r['drag']:>8.4f} {r['ke']:>5.2f}x")
    print("-" * len(hdr))
    m3 = torch.tensor([r["mae3"] for r in rows])
    print(f"\nMAE over beta,tau_f,U : mean {m3.mean():.4f}  sd {m3.std():.4f}  "
          f"range {m3.min():.4f}-{m3.max():.4f}")
    print(f"MAE over all six      : {rows[0]['mae6']:.4f}-{rows[-1]['mae6']:.4f} "
          f"(halved -- nu, kd, jac_scale are at truth and contribute zero)")
    print(f"draws rejected by the screens: {rejected}")
    print(f"xi across the family  : {min(r['xi'] for r in rows):.4f}-"
          f"{max(r['xi'] for r in rows):.4f}  (truth {xi_t:.4f})")

    if args.dry_run:
        print("\n--dry_run: nothing written")
        raise SystemExit(0)

    existing = [OUT_FMT.format(r["i"]) for r in rows if os.path.exists(OUT_FMT.format(r["i"]))]
    if existing and not args.overwrite:
        raise SystemExit(f"\nREFUSING TO WRITE: {len(existing)} file(s) already "
                         f"exist, e.g. {existing[0]}. Pass --overwrite to replace.")

    print()
    for r in rows:
        out = OUT_FMT.format(r["i"])
        torch.save(dict(
            values=r["vals"], names=list(true.keys()), true=true,
            factors=r["factors"], forcing="phillips",
            grid=dict(Ny=96, Nx=48, Lx=46.0, Ly=68.0),
            per_coeff_error=r["per_coeff"], pct_error=ERR_MEAN,
            realized_mae=float(r["mae6"]), realized_mae_learned=float(r["mae3"]),
            xi=r["xi"], xi_true=xi_t, drag=r["drag"], drag_true=drag_t,
            predicted_ke_ratio=float(r["ke"]),
            seed=args.seed, set_index=r["i"],
            direction="up" if r["sign"] > 0 else "down",
            err_mean=ERR_MEAN, err_sd=ERR_SD,
            note=(f"~50% error in beta, tau_f (Ekman drag rate r) and U only; nu, "
                  f"kd and jac_scale at TRUTH. Set r{r['i']} of {args.n}, direction "
                  f"'{'up' if r['sign'] > 0 else 'down'}': per-coefficient error "
                  f"magnitude ~ N({ERR_MEAN}, {ERR_SD}^2) with the sign shared "
                  f"across the three, so xi = {r['xi']:.4f} stays near truth's "
                  f"{xi_t:.4f}. MAE {r['mae3']:.4f} over the three learned "
                  f"coefficients, {r['mae6']:.4f} over all six. Screened on "
                  f"baroclinic instability, xi, tau_f/U and the hyperviscous step "
                  f"limit, but NOT verified by integration -- unlike btu50_up. "
                  f"AD-3DVar additionally needs a --c0_snaps climatology built "
                  f"from THIS set's free run. Built by make_perturbed_multi.py "
                  f"(seed {args.seed}).")), out)
        print(f"wrote {os.path.relpath(out, REPO)}")
