#!/usr/bin/env python3

import numpy as np

INFILE  = "deltaW3_diagnostic.dat"
OUTFILE = "deltaW3_reference_30_30_100.dat"

REF_R12 = 30.0
REF_R13 = 30.0
REF_TH  = 100.0

data = np.loadtxt(INFILE, comments="#")

# columns:
# 0 r12
# 1 r13
# 2 theta
# 3 r23
# 4 W3
# 5 U12
# 6 U13
# 7 U23
# 8 DeltaW3
# 9 probability
# 10 valid

mask_ref = (
    np.isclose(data[:,0], REF_R12)
    &
    np.isclose(data[:,1], REF_R13)
    &
    np.isclose(data[:,2], REF_TH)
)

if np.sum(mask_ref) != 1:
    raise RuntimeError(
        "Could not uniquely identify reference state."
    )

ref = data[mask_ref,8][0]

if not np.isfinite(ref):
    raise RuntimeError(
        "Reference DeltaW3 is not finite."
    )

print("============================================================")
print("DELTA W3 REFERENCE SHIFT")
print("============================================================")
print(
    f"Reference = "
    f"({REF_R12:.1f}, {REF_R13:.1f}, {REF_TH:.1f} deg)"
)
print(
    f"Raw DeltaW3 at reference = "
    f"{ref:.8f} kcal/mol"
)
print()

delta_shifted = data[:,8].copy()

valid = (
    data[:,10] == 1
) & np.isfinite(delta_shifted)

delta_shifted[valid] -= ref

print(
    f"Shifted minimum = "
    f"{np.nanmin(delta_shifted):.8f} kcal/mol"
)

print(
    f"Shifted maximum = "
    f"{np.nanmax(delta_shifted):.8f} kcal/mol"
)


# ============================================================
# CHECK REFERENCE AFTER SHIFT
# ============================================================

ref_new = delta_shifted[mask_ref][0]

print(
    f"Reference after shift = "
    f"{ref_new:.12f} kcal/mol"
)


# ============================================================
# WRITE OUTPUT
# ============================================================

with open(OUTFILE, "w") as out:

    out.write(
        "# Referenced nonadditive three-DNA PMF\n"
    )

    out.write(
        "# DeltaW3 = W3 - U12 - U13 - U23\n"
    )

    out.write(
        "# Additive constant fixed using "
        "(r12,r13,theta)=(30,30,100 deg)\n"
    )

    out.write(
        f"# Raw reference DeltaW3 = "
        f"{ref:.8f} kcal/mol\n"
    )

    out.write(
        "# Reference state set to DeltaW3 = 0\n"
    )

    out.write(
        "# r12_A r13_A theta_deg r23_A "
        "W3 U12 U13 U23 "
        "DeltaW3_raw DeltaW3_ref probability valid\n"
    )

    for i,row in enumerate(data):

        r12   = row[0]
        r13   = row[1]
        th    = row[2]
        r23   = row[3]
        W3    = row[4]
        U12   = row[5]
        U13   = row[6]
        U23   = row[7]
        draw  = row[8]
        prob  = row[9]
        flag  = int(row[10])

        dref = delta_shifted[i]

        out.write(
            f"{r12:8.3f} "
            f"{r13:8.3f} "
            f"{th:8.3f} "
            f"{r23:12.6f} "
            f"{W3:14.8f} "
            f"{U12:14.8f} "
            f"{U13:14.8f} "
            f"{U23:14.8f} "
            f"{draw:14.8f} "
            f"{dref:14.8f} "
            f"{prob:16.8e} "
            f"{flag:d}\n"
        )

print()
print(f"Written: {OUTFILE}")
print("============================================================")
