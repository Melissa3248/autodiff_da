"""Initialization tags: map a tag to the perturbed set a sweep starts from.

    from qg_init_sets import TAGS, init_params, c0_snaps, c0_std_frac, suffix

For each tag ('up', 'r1'..'r9') this gives, consistently:
  --init_params  QG/models/phillips_qg_perturbed_btu50_<tag>.pt
  --c0_snaps     QG/models/c0_snaps_btu50_<tag>.pt (that set's own climatology)
  --c0_std_frac  REF_FRAC * scale(REF_TAG) / scale(tag), which holds the
                 absolute background width fixed across initializations.
suffix() is "" for REF_TAG and "_init<tag>" otherwise.
"""
import functools
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "..", ".."))

REF_TAG = "up"          # btu50_up: reference initialization
REF_FRAC = 0.216        # its --c0_std_frac

TAGS = [REF_TAG] + [f"r{i}" for i in range(1, 10)]

PARAMS_FMT = "QG/models/phillips_qg_perturbed_btu50_{tag}.pt"
C0_FMT = "QG/models/c0_snaps_btu50_{tag}.pt"

# methods whose background comes from --c0_snaps
NEEDS_C0 = ("3DVar", "Ens3DVar")


def check(tag):
    if tag not in TAGS:
        sys.exit(f"unknown initialization {tag!r}; expected one of "
                 f"{' '.join(TAGS)}")
    return tag


def init_params(tag):
    return PARAMS_FMT.format(tag=check(tag))


def c0_snaps(tag):
    return C0_FMT.format(tag=check(tag))


def suffix(tag):
    """'' for the reference initialization, '_init<tag>' for any other."""
    return "" if check(tag) == REF_TAG else f"_init{tag}"


@functools.lru_cache(maxsize=None)
def _scale(tag):
    """Mean per-cell anomaly std of one climatology (scale = 1)."""
    import torch
    path = os.path.join(REPO, c0_snaps(tag))
    if not os.path.exists(path):
        sys.exit(f"missing climatology {c0_snaps(tag)}\n"
                 f"  --c0_std_frac cannot be derived without it. Build it with\n"
                 f"    python QG/models/submit_c0_jobs.py --submit "
                 f"--indices {tag.lstrip('r')}")
    X = torch.load(path, weights_only=False)["X"].double()
    A = X - X.mean(dim=0, keepdim=True)
    return float((A.pow(2).sum(dim=0) / max(A.shape[0] - 1, 1)).sqrt().mean())


def c0_std_frac(tag):
    """--c0_std_frac matching btu50_up's absolute background width."""
    if check(tag) == REF_TAG:
        return REF_FRAC
    return REF_FRAC * _scale(REF_TAG) / _scale(tag)


def require(tag, methods):
    """Exit before submitting if the coefficient set or (for 3DVar methods)
    the climatology is missing; the driver would otherwise silently fall back
    to the truth climatology."""
    missing = []
    if not os.path.exists(os.path.join(REPO, init_params(tag))):
        missing.append(init_params(tag))
    if any(m in NEEDS_C0 for m in methods) \
            and not os.path.exists(os.path.join(REPO, c0_snaps(tag))):
        missing.append(c0_snaps(tag) + "   <- QG/models/submit_c0_jobs.py")
    if missing:
        sys.exit(f"initialization {tag!r} is not ready:\n  "
                 + "\n  ".join(missing))


def describe(tag, methods):
    """One block for a submitter to print before it writes anything."""
    lines = [f"initialization {tag}"
             + ("   (reference; paths unchanged)" if tag == REF_TAG
                else f"   -> results tagged '{suffix(tag)}'"),
             f"  --init_params   {init_params(tag)}"]
    if any(m in NEEDS_C0 for m in methods):
        f = c0_std_frac(tag)
        lines.append(f"  --c0_snaps      {c0_snaps(tag)}")
        lines.append(f"  --c0_std_frac   {f:.4g}"
                     + ("" if tag == REF_TAG else
                        f"   (rescaled from {REF_FRAC} so the background width "
                        f"matches {REF_TAG}'s)"))
    return "\n".join(lines)
