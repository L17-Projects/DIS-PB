#!/usr/bin/env python3

import numpy as np
from scipy.interpolate import RBFInterpolator


# ============================================================
# INPUT / OUTPUT
# ============================================================

INFILE = "deltaW3_surface_clean.dat"

TABLE_FILE = "dna_deltaW3.table"
DESC_FILE  = "dna_deltaW3.3b"

SECTION = "DELTAW3"
ELEMENT = "DNA"


# ============================================================
# LAMMPS TABLE GRID
# ============================================================

N = 36

RMIN = 20.0
RMAX = 34.0

dr = (RMAX - RMIN) / (N - 1)

# LAMMPS source:
# dtheta = 180 / (2*N)
DTHETA = 180.0 / (2 * N)

# Just like the SPC/E example, table values are stored at
# angular bin CENTERS:
#
# 0.5*dtheta, 1.5*dtheta, ...
#
theta_table = (
    np.arange(2 * N) + 0.5
) * DTHETA

r_table = np.linspace(
    RMIN,
    RMAX,
    N
)


# The neighbor cutoff should cover the outer half-bin.
CUTOFF = RMAX + 0.5 * dr


# ============================================================
# SMOOTH FIT SETTINGS
#
# Data uncertainty itself is several tenths kcal/mol.
# A small RBF smoothing avoids fitting statistical noise exactly.
# ============================================================

RBF_SMOOTHING = 0.10


# ============================================================
# SWITCHING REGIONS
#
# Original sampled domain:
#   r12,r13 = 22--30 A
#   theta   = 50--100 deg
#
# We smoothly switch the potential to zero outside this domain
# rather than extrapolating it indefinitely.
# ============================================================

# radial inner switch
R_IN_0 = 20.0
R_IN_1 = 22.0

# radial outer switch
R_OUT_0 = 30.0
R_OUT_1 = 34.0

# r23 short-contact switch
R23_0 = 20.5
R23_1 = 21.0

# angular switches
TH_LOW_0  = 40.0
TH_LOW_1  = 50.0

TH_HIGH_0 = 100.0
TH_HIGH_1 = 110.0


# ============================================================
# READ CLEAN DELTA W3 DATA
#
# columns:
# 0 r12
# 1 r13
# 2 theta
# 3 r23
# 4 DeltaW3_ref
# 5 probability
# 6 masked
# ============================================================

data = np.loadtxt(
    INFILE,
    comments="#"
)

usable = (
    (data[:,6] == 0)
    &
    np.isfinite(data[:,4])
)

train = data[usable]

r12_train = train[:,0]
r13_train = train[:,1]
th_train  = train[:,2]
y_train   = train[:,4]


print("============================================================")
print("LAMMPS THREEBODY TABLE GENERATOR")
print("============================================================")

print(f"Training points : {len(train)}")
print(f"N               : {N}")
print(f"rmin            : {RMIN:.4f}")
print(f"rmax            : {RMAX:.4f}")
print(f"dr              : {dr:.4f}")
print(f"angular bins    : {2*N}")
print(f"dtheta          : {DTHETA:.4f} deg")
print(f"cutoff          : {CUTOFF:.4f}")
print()


# ============================================================
# NORMALIZE INPUT VARIABLES FOR RBF
#
# Natural sampled spacings were approximately:
#
# distance : 2 A
# angle    : 10 deg
#
# Scale accordingly so all dimensions have comparable numerical
# weight in the RBF fit.
# ============================================================

def scaled_coords(r12, r13, th):

    return np.column_stack((
        np.asarray(r12) / 2.0,
        np.asarray(r13) / 2.0,
        np.asarray(th)  / 10.0
    ))


X_train = scaled_coords(
    r12_train,
    r13_train,
    th_train
)


# ============================================================
# SMOOTH RBF FIT
# ============================================================

rbf = RBFInterpolator(
    X_train,
    y_train,
    kernel="thin_plate_spline",
    smoothing=RBF_SMOOTHING
)


# ============================================================
# TRAINING DIAGNOSTIC
# ============================================================

yfit = rbf(X_train)

resid = yfit - y_train

print("RBF fit diagnostic:")
print(
    f"  RMSE = "
    f"{np.sqrt(np.mean(resid**2)):.6f} kcal/mol"
)
print(
    f"  MAE  = "
    f"{np.mean(np.abs(resid)):.6f} kcal/mol"
)
print(
    f"  MAX  = "
    f"{np.max(np.abs(resid)):.6f} kcal/mol"
)

print()


# ============================================================
# SMOOTHSTEP
# ============================================================

def smoothstep01(x):

    x = np.clip(
        x,
        0.0,
        1.0
    )

    return (
        x*x*(3.0 - 2.0*x)
    )


def switch_up(x, a, b):

    if x <= a:
        return 0.0

    if x >= b:
        return 1.0

    return smoothstep01(
        (x-a)/(b-a)
    )


def switch_down(x, a, b):

    if x <= a:
        return 1.0

    if x >= b:
        return 0.0

    return 1.0 - smoothstep01(
        (x-a)/(b-a)
    )


# ============================================================
# BASE INTERPOLATED DELTA W3
#
# We do NOT allow the RBF to freely extrapolate beyond the
# all-atom sampled region.
#
# Instead, coordinates are clamped to:
#
# r = 22--30 A
# theta = 50--100 deg
#
# and switching functions take the interaction smoothly to 0.
# ============================================================

def base_delta(r12, r13, theta):

    # enforce r12/r13 symmetry
    rr1 = min(r12, r13)
    rr2 = max(r12, r13)

    rr1 = np.clip(rr1, 22.0, 30.0)
    rr2 = np.clip(rr2, 22.0, 30.0)

    tt = np.clip(
        theta,
        50.0,
        100.0
    )

    X = scaled_coords(
        [rr1],
        [rr2],
        [tt]
    )

    return float(rbf(X)[0])


# ============================================================
# PRODUCTION THREEBODY ENERGY
# ============================================================

def delta_energy(r12, r13, theta):

    # --------------------------------------------------------
    # r23 from law of cosines
    # --------------------------------------------------------

    tr = np.deg2rad(theta)

    r23sq = (
        r12*r12
        +
        r13*r13
        -
        2.0*r12*r13*np.cos(tr)
    )

    r23sq = max(
        r23sq,
        0.0
    )

    r23 = np.sqrt(r23sq)


    # --------------------------------------------------------
    # switches for r12 and r13
    # --------------------------------------------------------

    sr12 = (
        switch_up(
            r12,
            R_IN_0,
            R_IN_1
        )
        *
        switch_down(
            r12,
            R_OUT_0,
            R_OUT_1
        )
    )

    sr13 = (
        switch_up(
            r13,
            R_IN_0,
            R_IN_1
        )
        *
        switch_down(
            r13,
            R_OUT_0,
            R_OUT_1
        )
    )


    # --------------------------------------------------------
    # Exclude very compact r23 geometries
    # --------------------------------------------------------

    sr23 = switch_up(
        r23,
        R23_0,
        R23_1
    )


    # --------------------------------------------------------
    # Angular switching
    # --------------------------------------------------------

    sth = (
        switch_up(
            theta,
            TH_LOW_0,
            TH_LOW_1
        )
        *
        switch_down(
            theta,
            TH_HIGH_0,
            TH_HIGH_1
        )
    )


    S = (
        sr12
        *
        sr13
        *
        sr23
        *
        sth
    )

    if S == 0.0:
        return 0.0

    return (
        S
        *
        base_delta(
            r12,
            r13,
            theta
        )
    )


# ============================================================
# NUMERICAL DERIVATIVES OF FULL SWITCHED POTENTIAL
#
# dU/dr12
# dU/dr13
# dU/dtheta(degrees)
# ============================================================

HR = 1.0e-3
HT = 1.0e-3


def derivatives(r12, r13, theta):

    dUdr12 = (
        delta_energy(
            r12 + HR,
            r13,
            theta
        )
        -
        delta_energy(
            r12 - HR,
            r13,
            theta
        )
    ) / (2.0 * HR)


    dUdr13 = (
        delta_energy(
            r12,
            r13 + HR,
            theta
        )
        -
        delta_energy(
            r12,
            r13 - HR,
            theta
        )
    ) / (2.0 * HR)


    dUdth_deg = (
        delta_energy(
            r12,
            r13,
            theta + HT
        )
        -
        delta_energy(
            r12,
            r13,
            theta - HT
        )
    ) / (2.0 * HT)


    return (
        dUdr12,
        dUdr13,
        dUdth_deg
    )


# ============================================================
# CONVERT DERIVATIVES TO LAMMPS f11...f32
#
# Let
#
# a = r_j - r_i
# b = r_k - r_i
#
# LAMMPS uses:
#
# Fi = a*f11 + b*f12
#
# Fj = a*f21 + (b-a)*f22
#
# Fk = b*f31 + (b-a)*f32
#
# For U(r12,r13,theta):
#
# dU/dtheta must be per RADIAN in the analytical gradient.
# ============================================================

def force_coefficients(r12, r13, theta):

    U = delta_energy(
        r12,
        r13,
        theta
    )

    dUdr12, dUdr13, dUdth_deg = derivatives(
        r12,
        r13,
        theta
    )


    # convert:
    #
    # dU/dtheta(rad)
    # =
    # dU/dtheta(deg) * 180/pi

    dUdth = (
        dUdth_deg
        *
        180.0 / np.pi
    )


    th_rad = np.deg2rad(
        theta
    )

    st = np.sin(th_rad)
    ct = np.cos(th_rad)


    # Table angular points never equal exactly 0 or 180,
    # but protect against numerical singularities anyway.

    if abs(st) < 1.0e-10:

        angular_common = 0.0
        angular_r12 = 0.0
        angular_r13 = 0.0

    else:

        angular_common = (
            dUdth
            /
            (r12 * r13 * st)
        )

        angular_r12 = (
            dUdth * ct
            /
            (r12*r12 * st)
        )

        angular_r13 = (
            dUdth * ct
            /
            (r13*r13 * st)
        )


    # --------------------------------------------------------
    # Coefficients matching pair_threebody_table.cpp
    # --------------------------------------------------------

    f22 = angular_common

    f32 = -angular_common


    f21 = (
        -dUdr12 / r12
        -
        angular_r12
        +
        angular_common
    )


    f31 = (
        -dUdr13 / r13
        -
        angular_r13
        +
        angular_common
    )


    # Translational-force consistency:
    f11 = -f21
    f12 = -f31


    return (
        f11,
        f12,
        f21,
        f22,
        f31,
        f32,
        U
    )


# ============================================================
# WRITE SYMMETRIC TABLE
#
# Exact order expected by the LAMMPS lookup:
#
# for nr12 = 0 .. N-1
#   for nr13 = nr12 .. N-1
#     for theta bin = 0 .. 2N-1
#
# Total:
#
# N*N*(N+1)
# ============================================================

expected_rows = (
    N * N * (N + 1)
)

counter = 0


with open(
    TABLE_FILE,
    "w"
) as out:

    out.write(
        f"{SECTION}\n"
    )

    out.write(
        f"N {N} "
        f"rmin {RMIN:.8f} "
        f"rmax {RMAX:.8f}\n\n"
    )


    for i in range(N):

        r12 = r_table[i]

        for j in range(i, N):

            r13 = r_table[j]

            for theta in theta_table:

                (
                    f11,
                    f12,
                    f21,
                    f22,
                    f31,
                    f32,
                    U
                ) = force_coefficients(
                    r12,
                    r13,
                    theta
                )

                counter += 1

                out.write(
                    f"{counter:8d} "
                    f"{r12:12.6f} "
                    f"{r13:12.6f} "
                    f"{theta:12.6f} "
                    f"{f11:16.8e} "
                    f"{f12:16.8e} "
                    f"{f21:16.8e} "
                    f"{f22:16.8e} "
                    f"{f31:16.8e} "
                    f"{f32:16.8e} "
                    f"{U:16.8e}\n"
                )


if counter != expected_rows:

    raise RuntimeError(
        f"Wrong number of rows: "
        f"{counter} vs expected {expected_rows}"
    )


# ============================================================
# WRITE THREEBODY DESCRIPTOR FILE
#
# Same 8-line structure as spce.3b
# ============================================================

with open(
    DESC_FILE,
    "w"
) as out:

    out.write(
        f"{ELEMENT}\n"
    )

    out.write(
        f"{ELEMENT}\n"
    )

    out.write(
        f"{ELEMENT}\n"
    )

    out.write(
        f"{CUTOFF:.8f}\n"
    )

    out.write(
        f"{TABLE_FILE}\n"
    )

    out.write(
        f"{SECTION}\n"
    )

    out.write(
        "linear\n"
    )

    out.write(
        f"{N}\n"
    )


# ============================================================
# FINAL SANITY CHECKS
# ============================================================

print("============================================================")
print("TABLE WRITTEN")
print("============================================================")

print(
    f"Table      : {TABLE_FILE}"
)

print(
    f"Descriptor : {DESC_FILE}"
)

print(
    f"Rows       : {counter}"
)

print(
    f"Expected   : {expected_rows}"
)


# Force-coefficient identities
max_consistency = 0.0

test_points = [
    (22.0, 22.0, 60.0),
    (24.0, 24.0, 90.0),
    (26.0, 28.0, 80.0),
    (28.0, 30.0, 90.0),
    (30.0, 30.0, 100.0),
]

print()
print("Representative production potential:")

for r12, r13, th in test_points:

    vals = force_coefficients(
        r12,
        r13,
        th
    )

    f11,f12,f21,f22,f31,f32,U = vals

    err = max(
        abs(f11 + f21),
        abs(f12 + f31),
        abs(f22 + f32)
    )

    max_consistency = max(
        max_consistency,
        err
    )

    print(
        f"  ({r12:4.1f},{r13:4.1f},{th:5.1f}) "
        f"U={U:10.6f} "
        f"force_identity_err={err:.3e}"
    )


print()
print(
    f"Maximum force identity error = "
    f"{max_consistency:.3e}"
)

print("============================================================")
