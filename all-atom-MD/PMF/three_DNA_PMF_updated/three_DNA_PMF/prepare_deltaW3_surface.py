#!/usr/bin/env python3

import numpy as np

INFILE = "deltaW3_reference_30_30_100.dat"
OUTFILE = "deltaW3_surface_clean.dat"

# Conservative lower distance for applying the many-body correction.
# Pair hard core / strong pair repulsion handles closer configurations.
R3_MIN = 21.0

data = np.loadtxt(INFILE, comments="#")

# Columns:
# 0 r12
# 1 r13
# 2 theta
# 3 r23
# 4 W3
# 5 U12
# 6 U13
# 7 U23
# 8 DeltaW3_raw
# 9 DeltaW3_ref
# 10 probability
# 11 valid

r12 = data[:,0]
r13 = data[:,1]
th   = data[:,2]
r23  = data[:,3]

delta = data[:,9]
prob  = data[:,10]
valid_original = data[:,11].astype(int)

# ============================================================
# TRUST / GEOMETRY MASK
# ============================================================

usable = (
    (valid_original == 1)
    &
    np.isfinite(delta)
    &
    (r12 >= R3_MIN)
    &
    (r13 >= R3_MIN)
    &
    (r23 >= R3_MIN)
)

print("============================================================")
print("CLEAN DELTA W3 SURFACE")
print("============================================================")

print(f"Input points          : {len(data)}")
print(f"Usable points         : {np.sum(usable)}")
print(f"Masked points         : {np.sum(~usable)}")
print(f"Three-body minimum r  : {R3_MIN:.3f} A")

print()

print("Masked configurations:")
print("r12      r13      theta      r23       DeltaW3")

for i in np.where(~usable)[0]:

    print(
        f"{r12[i]:8.3f} "
        f"{r13[i]:8.3f} "
        f"{th[i]:8.3f} "
        f"{r23[i]:9.4f} "
        f"{delta[i]:12.6f}"
    )

# ============================================================
# STATISTICS FOR RETAINED REGION
# ============================================================

d = delta[usable]

print()
print("Retained DeltaW3:")
print(f"minimum = {np.min(d):.6f} kcal/mol")
print(f"maximum = {np.max(d):.6f} kcal/mol")
print(f"mean    = {np.mean(d):.6f} kcal/mol")
print(f"median  = {np.median(d):.6f} kcal/mol")

# ============================================================
# WRITE
# ============================================================

with open(OUTFILE, "w") as out:

    out.write("# Clean nonadditive 3-DNA surface\n")
    out.write("# DeltaW3 referenced to (30,30,100 deg)\n")
    out.write(
        f"# Three-body correction regarded as sampled only when "
        f"all pair distances >= {R3_MIN:.3f} A\n"
    )
    out.write(
        "# masked=1 means do NOT use this point for interpolation\n"
    )
    out.write(
        "# r12_A r13_A theta_deg r23_A "
        "DeltaW3_ref probability masked\n"
    )

    for i in range(len(data)):

        masked = 0 if usable[i] else 1

        out.write(
            f"{r12[i]:8.3f} "
            f"{r13[i]:8.3f} "
            f"{th[i]:8.3f} "
            f"{r23[i]:12.6f} "
            f"{delta[i]:14.8f} "
            f"{prob[i]:16.8e} "
            f"{masked:d}\n"
        )

print()
print(f"Written: {OUTFILE}")
print("============================================================")
