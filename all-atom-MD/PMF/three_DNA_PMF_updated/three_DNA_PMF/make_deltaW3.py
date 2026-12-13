#!/usr/bin/env python3

import numpy as np


# ============================================================
# INPUT / OUTPUT
# ============================================================

W3_FILE = "pmf_3dna_174_trim300000_symprob.dat"

PAIR_FILE = "dna_pmf_spd_table_hardcore_deep.table"

OUTFILE = "deltaW3_diagnostic.dat"


# ============================================================
# PAIR-PMF CONVENTION
# ============================================================

# Below this distance the pair table is an imposed quadratic
# hard core, NOT the measured pair PMF.
PAIR_PHYSICAL_MIN = 19.495

# Hermite tail reaches exactly zero here.
PAIR_ZERO = 45.0


# ============================================================
# READ 3-BODY PMF
#
# columns:
# r12 r13 theta W3 probability
# ============================================================

w3data = np.loadtxt(
    W3_FILE,
    comments="#"
)

if w3data.shape[1] < 5:
    raise RuntimeError(
        f"Unexpected W3 file format: {W3_FILE}"
    )

r12_all = w3data[:, 0]
r13_all = w3data[:, 1]
theta_all = w3data[:, 2]
W3_all = w3data[:, 3]
P_all = w3data[:, 4]


# ============================================================
# READ LAMMPS PAIR TABLE
#
# Expected numeric rows:
#
# index   r   energy   force
# ============================================================

pair_rows = []

with open(PAIR_FILE) as fh:

    for line in fh:

        s = line.strip()

        if not s:
            continue

        if s.startswith("#"):
            continue

        parts = s.split()

        if len(parts) < 4:
            continue

        try:
            idx = int(parts[0])
            r = float(parts[1])
            e = float(parts[2])
            f = float(parts[3])

        except ValueError:
            continue

        pair_rows.append(
            (r, e, f)
        )


if len(pair_rows) == 0:
    raise RuntimeError(
        f"No numeric pair-table rows found in {PAIR_FILE}"
    )


pair_rows = np.asarray(
    pair_rows,
    dtype=float
)

pair_r = pair_rows[:, 0]
pair_E = pair_rows[:, 1]
pair_F = pair_rows[:, 2]


# Sort just in case
order = np.argsort(pair_r)

pair_r = pair_r[order]
pair_E = pair_E[order]
pair_F = pair_F[order]


print("============================================================")
print("DELTA W3 CONSTRUCTION")
print("============================================================")

print(f"W3 file             : {W3_FILE}")
print(f"Pair file           : {PAIR_FILE}")

print(
    f"Pair table range    : "
    f"{pair_r.min():.3f} -- {pair_r.max():.3f} A"
)

print(
    f"Physical pair min   : "
    f"{PAIR_PHYSICAL_MIN:.3f} A"
)

print(
    f"Pair zero distance  : "
    f"{PAIR_ZERO:.3f} A"
)

print(f"W3 grid points      : {len(w3data)}")

print("============================================================")


# ============================================================
# PAIR ENERGY FUNCTION
#
# r < 19.495:
#     INVALID for DeltaW3 subtraction
#
# 19.495 <= r <= 45:
#     interpolate actual CG pair table
#
# r > 45:
#     pair interaction = 0
# ============================================================

def U2(r):

    if r < PAIR_PHYSICAL_MIN:
        return np.nan

    if r >= PAIR_ZERO:
        return 0.0

    return np.interp(
        r,
        pair_r,
        pair_E
    )


# ============================================================
# BUILD DELTA W3
# ============================================================

results = []

n_valid = 0
n_invalid = 0

invalid_points = []


for r12, r13, theta, W3, prob in zip(
    r12_all,
    r13_all,
    theta_all,
    W3_all,
    P_all
):

    theta_rad = np.deg2rad(theta)

    # Law of cosines
    r23_sq = (
        r12**2
        +
        r13**2
        -
        2.0 * r12 * r13 * np.cos(theta_rad)
    )

    # Numerical safety
    r23_sq = max(
        r23_sq,
        0.0
    )

    r23 = np.sqrt(
        r23_sq
    )


    U12 = U2(r12)
    U13 = U2(r13)
    U23 = U2(r23)


    valid = (
        np.isfinite(W3)
        and
        np.isfinite(U12)
        and
        np.isfinite(U13)
        and
        np.isfinite(U23)
    )


    if valid:

        delta = (
            W3
            -
            U12
            -
            U13
            -
            U23
        )

        n_valid += 1

        flag = 1

    else:

        delta = np.nan

        n_invalid += 1

        flag = 0

        invalid_points.append(
            (
                r12,
                r13,
                theta,
                r23
            )
        )


    results.append(
        (
            r12,
            r13,
            theta,
            r23,
            W3,
            U12,
            U13,
            U23,
            delta,
            prob,
            flag
        )
    )


results = np.asarray(
    results,
    dtype=float
)


# ============================================================
# DIAGNOSTICS
# ============================================================

valid_mask = (
    results[:, 10] == 1
)

delta_valid = results[
    valid_mask,
    8
]


print()
print("============================================================")
print("RESULT SUMMARY")
print("============================================================")

print(f"Valid points         : {n_valid}")
print(f"Invalid points       : {n_invalid}")

if len(delta_valid) > 0:

    print(
        f"Raw DeltaW3 minimum  : "
        f"{np.min(delta_valid):.6f} kcal/mol"
    )

    print(
        f"Raw DeltaW3 maximum  : "
        f"{np.max(delta_valid):.6f} kcal/mol"
    )

    print(
        f"Raw DeltaW3 mean     : "
        f"{np.mean(delta_valid):.6f} kcal/mol"
    )

    print(
        f"Raw DeltaW3 median   : "
        f"{np.median(delta_valid):.6f} kcal/mol"
    )


# ============================================================
# REPORT INVALID POINTS
# ============================================================

if invalid_points:

    print()
    print("============================================================")
    print("POINTS OUTSIDE PHYSICAL PAIR-PMF DOMAIN")
    print("============================================================")

    print(
        "r12       r13       theta       r23"
    )

    for r12, r13, th, r23 in invalid_points:

        print(
            f"{r12:8.3f} "
            f"{r13:8.3f} "
            f"{th:10.3f} "
            f"{r23:10.6f}"
        )


# ============================================================
# CHECK r23 RANGE
# ============================================================

r23_values = results[:, 3]

print()
print("============================================================")
print("R23 RANGE")
print("============================================================")

print(
    f"Minimum r23 = "
    f"{np.min(r23_values):.6f} A"
)

print(
    f"Maximum r23 = "
    f"{np.max(r23_values):.6f} A"
)

print(
    f"Points with r23 >= {PAIR_ZERO:.1f} A: "
    f"{np.sum(r23_values >= PAIR_ZERO)}"
)


# ============================================================
# SYMMETRY CHECK
#
# DeltaW3(r12,r13,theta)
# should equal
# DeltaW3(r13,r12,theta)
# ============================================================

lookup = {}

for row in results:

    r12 = row[0]
    r13 = row[1]
    th = row[2]
    delta = row[8]

    lookup[
        (r12, r13, th)
    ] = delta


sym_errors = []

for row in results:

    r12 = row[0]
    r13 = row[1]
    th = row[2]

    a = row[8]

    key = (
        r13,
        r12,
        th
    )

    if key not in lookup:
        continue

    b = lookup[key]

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
print("DELTA W3 SYMMETRY CHECK")
print("============================================================")

if len(sym_errors) > 0:

    print(
        f"Mean symmetry error = "
        f"{np.mean(sym_errors):.12e}"
    )

    print(
        f"Maximum error       = "
        f"{np.max(sym_errors):.12e}"
    )


# ============================================================
# WRITE DIAGNOSTIC FILE
#
# IMPORTANT:
# DeltaW3 is NOT shifted here.
#
# We first inspect the raw nonadditive surface before deciding
# on the final reference / cutoff convention.
# ============================================================

with open(
    OUTFILE,
    "w"
) as out:

    out.write(
        "# Nonadditive three-DNA PMF diagnostic\n"
    )

    out.write(
        "# DeltaW3 = W3 - U2(r12) - U2(r13) - U2(r23)\n"
    )

    out.write(
        "# W3 source: "
        f"{W3_FILE}\n"
    )

    out.write(
        "# Pair source: "
        f"{PAIR_FILE}\n"
    )

    out.write(
        f"# Pair PMF considered physical only for "
        f"r >= {PAIR_PHYSICAL_MIN:.3f} A\n"
    )

    out.write(
        f"# Pair potential set to zero for "
        f"r >= {PAIR_ZERO:.3f} A\n"
    )

    out.write(
        "# NO additive shift has been applied to DeltaW3\n"
    )

    out.write(
        "# valid=0 means at least one pair distance lies "
        "inside the artificial hard-core domain\n"
    )

    out.write(
        "# r12_A r13_A theta_deg r23_A "
        "W3 U12 U13 U23 DeltaW3 probability valid\n"
    )


    for row in results:

        (
            r12,
            r13,
            th,
            r23,
            W3,
            U12,
            U13,
            U23,
            delta,
            prob,
            valid
        ) = row


        out.write(
            f"{r12:8.3f} "
            f"{r13:8.3f} "
            f"{th:8.3f} "
            f"{r23:12.6f} "
            f"{W3:14.8f} "
            f"{U12:14.8f} "
            f"{U13:14.8f} "
            f"{U23:14.8f} "
            f"{delta:14.8f} "
            f"{prob:16.8e} "
            f"{int(valid):d}\n"
        )


print()
print("============================================================")
print(f"Written: {OUTFILE}")
print("============================================================")
