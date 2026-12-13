#!/usr/bin/env python3

import os
import glob
import re
import sys
import numpy as np

from pymbar import MBAR


# ============================================================
# USER SETTINGS
# ============================================================

T = 300.0

# kcal/mol/K
kB = 0.0019872041
beta = 1.0 / (kB * T)

KR12 = 5.0
KR13 = 5.0
KTH  = 0.05

# Default: discard first 200 ps.
# Can override from command line:
#
# python3 analyze_3dna_pmf_174.py 200000
# python3 analyze_3dna_pmf_174.py 300000
#
TRIM_STEP = 200000

if len(sys.argv) > 1:
    TRIM_STEP = int(sys.argv[1])


# out.colvars.traj written every 100 MD steps.
# STRIDE 10 -> retained sample every 1000 MD steps = 1 ps.
STRIDE = 10

EXPECTED_WINDOWS = 174

OUTFILE = f"pmf_3dna_174_trim{TRIM_STEP}.dat"

OVERLAP_FILE = f"mbar_overlap_matrix_174_trim{TRIM_STEP}.dat"


# ============================================================
# WINDOW NAME PARSER
#
# Supports BOTH:
#
# win_r12_22.0_r13_24.0_th_90.0
# bridge_r12_23.0_r13_24.0_th_90.0
#
# ============================================================

pattern = re.compile(
    r"(?:win|bridge)_r12_([0-9.]+)_r13_([0-9.]+)_th_([0-9.]+)$"
)


def parse_window_name(path):

    name = os.path.basename(path)

    m = pattern.match(name)

    if m is None:
        raise ValueError(
            f"Cannot parse window directory: {name}"
        )

    return (
        float(m.group(1)),
        float(m.group(2)),
        float(m.group(3))
    )


# ============================================================
# FIND COMPLETED WINDOWS
# ============================================================

directories = (
    glob.glob("win_r12_*_r13_*_th_*")
    +
    glob.glob("bridge_r12_*_r13_*_th_*")
)

windows = []

for d in directories:

    restart = os.path.join(
        d,
        "umbrella_done.restart"
    )

    traj = os.path.join(
        d,
        "out.colvars.traj"
    )

    if not os.path.isfile(restart):
        continue

    if not os.path.isfile(traj):
        continue

    c12, c13, cth = parse_window_name(d)

    windows.append({
        "dir": d,
        "traj": traj,
        "c12": c12,
        "c13": c13,
        "cth": cth
    })


# Reproducible ordering
windows.sort(
    key=lambda w: (
        w["c12"],
        w["c13"],
        w["cth"],
        w["dir"]
    )
)


K = len(windows)

print("============================================================")
print("FINAL 3-DNA PMF / MBAR ANALYSIS")
print("============================================================")
print(f"Temperature             : {T} K")
print(f"Trim step               : {TRIM_STEP}")
print(f"Stride                  : {STRIDE}")
print(f"Completed states found  : {K}")
print(f"Expected states         : {EXPECTED_WINDOWS}")
print("============================================================")


if K != EXPECTED_WINDOWS:

    raise RuntimeError(
        f"Expected {EXPECTED_WINDOWS} completed states, "
        f"found {K}. "
        "Expected 150 original + 24 bridge states."
    )


# ============================================================
# CHECK FOR DUPLICATE THERMODYNAMIC STATES
# ============================================================

centers = [
    (w["c12"], w["c13"], w["cth"])
    for w in windows
]

if len(centers) != len(set(centers)):

    from collections import Counter

    counts = Counter(centers)

    duplicates = [
        x for x, n in counts.items()
        if n > 1
    ]

    raise RuntimeError(
        f"Duplicate umbrella states detected: {duplicates}"
    )


# ============================================================
# READ TRAJECTORIES
# ============================================================

all_samples = []
N_k = []

for i, w in enumerate(windows):

    data = []

    with open(w["traj"]) as fh:

        for line in fh:

            if not line.strip():
                continue

            if line.startswith("#"):
                continue

            p = line.split()

            if len(p) < 4:
                continue

            step = int(float(p[0]))

            if step < TRIM_STEP:
                continue

            r12 = float(p[1])
            r13 = float(p[2])
            th  = float(p[3])

            data.append(
                (step, r12, r13, th)
            )


    if len(data) == 0:

        raise RuntimeError(
            f"No usable samples in {w['traj']}"
        )


    data = np.asarray(
        data,
        dtype=float
    )

    # simple decorrelation stride
    data = data[::STRIDE]

    n = len(data)

    N_k.append(n)

    xyz = data[:, 1:4]

    all_samples.append(xyz)

    mean = xyz.mean(axis=0)
    std  = xyz.std(axis=0)

    print(
        f"{i:3d} "
        f"{w['dir']:45s} "
        f"N={n:5d} "
        f"mean=("
        f"{mean[0]:6.2f},"
        f"{mean[1]:6.2f},"
        f"{mean[2]:7.2f}) "
        f"std=("
        f"{std[0]:5.2f},"
        f"{std[1]:5.2f},"
        f"{std[2]:6.2f})"
    )


N_k = np.asarray(
    N_k,
    dtype=int
)

samples = np.concatenate(
    all_samples,
    axis=0
)

r12_all = samples[:, 0]
r13_all = samples[:, 1]
th_all  = samples[:, 2]

N_total = len(samples)


print("============================================================")
print(f"Total retained samples: {N_total}")
print("Building MBAR bias matrix...")
print("============================================================")


# ============================================================
# BUILD REDUCED BIAS ENERGY MATRIX
#
# u_kn[k,n] = beta * U_bias,k(x_n)
#
# Physical all-atom Hamiltonian is common to all umbrella
# states and therefore cancels in the MBAR state comparison.
# ============================================================

u_kn = np.zeros(
    (K, N_total),
    dtype=np.float64
)


for k, w in enumerate(windows):

    dr12 = (
        r12_all - w["c12"]
    )

    dr13 = (
        r13_all - w["c13"]
    )

    dth = (
        th_all - w["cth"]
    )


    ubias = (
        0.5 * KR12 * dr12**2
        +
        0.5 * KR13 * dr13**2
        +
        0.5 * KTH * dth**2
    )


    u_kn[k, :] = (
        beta * ubias
    )


# ============================================================
# RUN MBAR
# ============================================================

print("Running MBAR...")

mbar = MBAR(
    u_kn,
    N_k,
    verbose=True
)

print("MBAR converged.")


# ============================================================
# MBAR OVERLAP DIAGNOSTIC
# ============================================================

overlap = mbar.compute_overlap()

print("============================================================")
print("MBAR overlap scalar:")
print(overlap["scalar"])

print()
print("Largest overlap eigenvalues:")
print(overlap["eigenvalues"][:20])
print("============================================================")


np.savetxt(
    OVERLAP_FILE,
    overlap["matrix"],
    fmt="%.8e"
)

print(
    f"Saved overlap matrix to {OVERLAP_FILE}"
)


# ============================================================
# GLOBAL CONNECTIVITY CHECK
# ============================================================

M = overlap["matrix"]

# conservative symmetric overlap
S = np.minimum(
    M,
    M.T
)


def connected_components(threshold):

    nstates = S.shape[0]

    visited = np.zeros(
        nstates,
        dtype=bool
    )

    components = []

    for start in range(nstates):

        if visited[start]:
            continue

        stack = [start]

        visited[start] = True

        comp = []

        while stack:

            i = stack.pop()

            comp.append(i)

            neighbors = np.where(
                S[i, :] >= threshold
            )[0]

            for j in neighbors:

                if not visited[j]:

                    visited[j] = True
                    stack.append(j)

        components.append(comp)

    return components


print()
print("============================================================")
print("GLOBAL OVERLAP CONNECTIVITY")
print("============================================================")

for threshold in [
    0.001,
    0.002,
    0.005,
    0.010,
    0.020
]:

    comps = connected_components(
        threshold
    )

    sizes = sorted(
        [len(c) for c in comps],
        reverse=True
    )

    print(
        f"threshold={threshold:6.3f} "
        f"components={len(comps):3d} "
        f"sizes={sizes}"
    )


# ============================================================
# CALCULATE UNBIASED SAMPLE WEIGHTS
#
# MBAR denominator:
#
# sum_k N_k exp(f_k - u_kn)
#
# unbiased sample weights are proportional to inverse of this.
# ============================================================

f_k = mbar.f_k

terms = np.zeros(
    (K, N_total),
    dtype=np.float64
)


for k in range(K):

    terms[k, :] = (
        np.log(N_k[k])
        +
        f_k[k]
        -
        u_kn[k, :]
    )


# stable log-sum-exp
mx = np.max(
    terms,
    axis=0
)

log_denom = (
    mx
    +
    np.log(
        np.sum(
            np.exp(
                terms - mx
            ),
            axis=0
        )
    )
)


log_w = -log_denom


# normalize weights
mxw = np.max(log_w)

weights = np.exp(
    log_w - mxw
)

weights /= np.sum(weights)


print("============================================================")
print("Unbiased weights calculated.")
print(f"Sum weights: {weights.sum():.12f}")
print("============================================================")


# ============================================================
# DEFINE FINAL PHYSICAL PMF GRID
#
# IMPORTANT:
#
# Bridge states are used for MBAR connectivity only.
#
# Final PMF remains on original physical umbrella grid:
#
# r12/r13:
# 22, 24, 26, 28, 30 A
#
# theta:
# 50, 60, 70, 80, 90, 100 deg
# ============================================================

r_centers = np.array([
    22.,
    24.,
    26.,
    28.,
    30.
])

th_centers = np.array([
    50.,
    60.,
    70.,
    80.,
    90.,
    100.
])


# midpoint bin edges
r_edges = np.array([
    21.,
    23.,
    25.,
    27.,
    29.,
    31.
])

th_edges = np.array([
    45.,
    55.,
    65.,
    75.,
    85.,
    95.,
    105.
])


# ============================================================
# WEIGHTED 3D HISTOGRAM
# ============================================================

H, edges = np.histogramdd(

    np.column_stack(
        (
            r12_all,
            r13_all,
            th_all
        )
    ),

    bins=(
        r_edges,
        r_edges,
        th_edges
    ),

    weights=weights
)


Hsum = np.sum(H)

if Hsum <= 0.0:

    raise RuntimeError(
        "Weighted histogram has zero total probability."
    )


P = H / Hsum


# ============================================================
# RAW COORDINATE PMF
#
# NOTE:
# No geometric/Jacobian correction is applied here yet.
#
# This is the raw MBAR-reweighted PMF in the chosen
# (r12,r13,theta) coordinate measure.
#
# We will treat the planar geometric correction separately.
# ============================================================

PMF = np.full_like(
    P,
    np.nan,
    dtype=float
)

mask = P > 0.0

PMF[mask] = (
    -kB * T * np.log(P[mask])
)


# shift minimum to zero
PMF[mask] -= np.nanmin(
    PMF[mask]
)


# ============================================================
# SYMMETRY DIAGNOSTIC
#
# DNA2 and DNA3 are equivalent:
#
# W(r12,r13,theta)
# =
# W(r13,r12,theta)
# ============================================================

sym_errors = []

for i in range(len(r_centers)):

    for j in range(i + 1, len(r_centers)):

        for l in range(len(th_centers)):

            a = PMF[i, j, l]
            b = PMF[j, i, l]

            if (
                np.isfinite(a)
                and
                np.isfinite(b)
            ):

                sym_errors.append(
                    abs(a - b)
                )


sym_errors = np.asarray(
    sym_errors
)


print()
print("============================================================")
print("r12 <-> r13 SYMMETRY DIAGNOSTIC")
print("============================================================")

if len(sym_errors) > 0:

    print(
        "Mean |symmetry error|   = "
        f"{np.mean(sym_errors):.6f} kcal/mol"
    )

    print(
        "Median |symmetry error| = "
        f"{np.median(sym_errors):.6f} kcal/mol"
    )

    print(
        "Maximum |symmetry error|= "
        f"{np.max(sym_errors):.6f} kcal/mol"
    )

else:

    print(
        "No finite symmetry pairs available."
    )


# ============================================================
# WRITE OUTPUT
# ============================================================

with open(
    OUTFILE,
    "w"
) as out:

    out.write(
        "# Raw MBAR-reweighted 3-DNA PMF\n"
    )

    out.write(
        f"# T = {T} K\n"
    )

    out.write(
        f"# states = {K}\n"
    )

    out.write(
        f"# trim_step = {TRIM_STEP}\n"
    )

    out.write(
        f"# stride = {STRIDE}\n"
    )

    out.write(
        "# NO geometric/Jacobian correction applied yet\n"
    )

    out.write(
        "# r12_A  r13_A  theta_deg  "
        "PMF_kcal_per_mol  probability\n"
    )


    for i, r12 in enumerate(
        r_centers
    ):

        for j, r13 in enumerate(
            r_centers
        ):

            for l, th in enumerate(
                th_centers
            ):

                pmf = PMF[
                    i,
                    j,
                    l
                ]

                prob = P[
                    i,
                    j,
                    l
                ]


                if np.isnan(pmf):

                    out.write(
                        f"{r12:8.3f} "
                        f"{r13:8.3f} "
                        f"{th:8.3f} "
                        f"{'nan':>14s} "
                        f"{prob:16.8e}\n"
                    )

                else:

                    out.write(
                        f"{r12:8.3f} "
                        f"{r13:8.3f} "
                        f"{th:8.3f} "
                        f"{pmf:14.8f} "
                        f"{prob:16.8e}\n"
                    )


print()
print("============================================================")
print("FINISHED")
print("============================================================")
print(f"States used        : {K}")
print(f"Trim step          : {TRIM_STEP}")
print(f"PMF output         : {OUTFILE}")
print(f"Overlap matrix     : {OVERLAP_FILE}")
print("============================================================")
