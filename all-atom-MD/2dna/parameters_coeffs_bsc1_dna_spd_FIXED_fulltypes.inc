# LAMMPS Input File (License CC BY 4.0)
# By Simon Gravelle, Jacob R. Gissinger, and Axel Kohlmeyer  
# The DOI will be added upon publication
# Find more on GitHub: https://github.com/lammpstutorials



# --- Masses (global atom types) ---
mass 1 15.9994   # OW  (water oxygen, TIP3P)
mass 2 1.008     # HW  (water hydrogen, TIP3P)
mass 3 22.990    # Na+
mass 4 35.453    # Cl-
# DNA (parmbsc1) atom types 5-31 (element-based labels; mapping comes from bsc1 type list)
mass 5  30.9700000  # P   (DNA phosphate)
mass 6  16.0000000  # O   (DNA oxygen)
mass 7  16.0000000  # O   (DNA oxygen)
mass 8  12.0100000  # C   (DNA carbon)
mass 9   1.0080000  # H   (DNA hydrogen)
mass 10 12.0100000  # C   (DNA carbon)
mass 11  1.0080000  # H   (DNA hydrogen)
mass 12 14.0100000  # N   (DNA nitrogen)
mass 13 12.0100000  # C   (DNA carbon)
mass 14  1.0080000  # H   (DNA hydrogen)
mass 15  1.0080000  # H   (DNA hydrogen)
mass 16 12.0100000  # C   (DNA carbon)
mass 17 14.0100000  # N   (DNA nitrogen)
mass 18  1.0080000  # H   (DNA hydrogen)
mass 19 14.0100000  # N   (DNA nitrogen)
mass 20 12.0100000  # C   (DNA carbon)
mass 21 16.0000000  # O   (DNA oxygen)
mass 22 12.0100000  # C   (DNA carbon)
mass 23  1.0080000  # H   (DNA hydrogen)
mass 24 12.0100000  # C   (DNA carbon)
mass 25 14.0100000  # N   (DNA nitrogen)
mass 26 12.0100000  # C   (DNA carbon)
mass 27  1.0080000  # H   (DNA hydrogen)
mass 28 14.0100000  # N   (DNA nitrogen)
mass 29 12.0100000  # C   (DNA carbon)
mass 30 12.0100000  # C   (DNA carbon)
mass 31 12.0100000  # C   (DNA carbon)
# Spermidine (SPD3+) atom types 32-37
mass 32 14.0100000  # N   (SPD terminal N)
mass 33 12.0100000  # C   (SPD carbon)
mass 34 14.0100000  # N   (SPD internal N)
mass 35  1.0080000  # H   (SPD H on N)
mass 36  1.0080000  # H   (SPD H on C near N)
mass 37  1.0080000  # H   (SPD H on C far from N)

# --- Pair coefficients (water/ions + DNA bsc1 + SPD) ---
pair_coeff 1 1 0.1521 3.1507 #0.155 3.165
pair_coeff 2 2 0.0 0.0 # eps(O–H) = sqrt(0.1521 * 0) = 0 → no LJ on O–H, correct for TIP3P original.
pair_coeff 3 3 0.08744  2.43928 #0.04690 2.4299
pair_coeff 4 4 0.03559  4.47766 #0.1500 4.04470
pair_coeff 5 5   0.2000000   3.7417746
pair_coeff 6 6   0.2100000   2.9599219
pair_coeff 7 7   0.1700000   3.0000123
pair_coeff 8 8   0.1094000   3.3996695
pair_coeff 9 9   0.0157000   2.4713530
pair_coeff 10 10   0.1094000   3.3996695
pair_coeff 11 11   0.0157000   2.2931733
pair_coeff 12 12   0.1700000   3.2499985
pair_coeff 13 13   0.0860000   3.3996695
pair_coeff 14 14   0.0150000   2.5105526
pair_coeff 15 15   0.0150000   2.5996425
pair_coeff 16 16   0.0860000   3.3996695
pair_coeff 17 17   0.1700000   3.2499985
pair_coeff 18 18   0.0157000   1.0690785
pair_coeff 19 19   0.1700000   3.2499985
pair_coeff 20 20   0.0860000   3.3996695
pair_coeff 21 21   0.2100000   2.9599219
pair_coeff 22 22   0.1094000   3.3996695
pair_coeff 23 23   0.0157000   2.6495328
pair_coeff 24 24   0.0860000   3.3996695
pair_coeff 25 25   0.1700000   3.2499985
pair_coeff 26 26   0.0860000   3.3996695
pair_coeff 27 27   0.0150000   2.4214627
pair_coeff 28 28   0.1700000   3.2499985
pair_coeff 29 29   0.0860000   3.3996695
pair_coeff 30 30   0.0860000   3.3996695
pair_coeff 31 31   0.0860000   3.3996695
pair_coeff 32 32 0.1700000 3.2499985 # was type 1 # --- Spermidine (SPD3+) LJ params (eps[kcal/mol] sigma[Å]) ---
pair_coeff 33 33 0.1078000 3.3977095 # was type 2
pair_coeff 34 34 0.1700000 3.2499985 # was type 3
pair_coeff 35 35 0.0100000 1.1064962 # was type 4
pair_coeff 36 36 0.0208000 1.8874580 # was type 5
pair_coeff 37 37 0.0208000 2.6001770 # was type 6

# --- Bond coefficients (DNA bsc1 + water + SPD) ---
bond_coeff 1 2.30000000e+02 1.61000000e+00
bond_coeff 2 5.25000000e+02 1.48000000e+00
bond_coeff 3 3.20000000e+02 1.41000000e+00
bond_coeff 4 3.40000000e+02 1.09000000e+00
bond_coeff 5 3.10000000e+02 1.52600000e+00
bond_coeff 6 3.37000000e+02 1.47500000e+00
bond_coeff 7 4.48000000e+02 1.36500000e+00
bond_coeff 8 3.67000000e+02 1.08000000e+00
bond_coeff 9 5.49000000e+02 1.35000000e+00
bond_coeff 10 4.27000000e+02 1.43300000e+00
bond_coeff 11 4.81000000e+02 1.34000000e+00
bond_coeff 12 4.34000000e+02 1.01000000e+00
bond_coeff 13 4.83000000e+02 1.33900000e+00
bond_coeff 14 4.24000000e+02 1.38300000e+00
bond_coeff 15 4.57000000e+02 1.35800000e+00
bond_coeff 16 5.70000000e+02 1.22900000e+00
bond_coeff 17 3.17000000e+02 1.51000000e+00
bond_coeff 18 4.10000000e+02 1.44400000e+00
bond_coeff 19 4.18000000e+02 1.38800000e+00
bond_coeff 20 4.40000000e+02 1.37100000e+00
bond_coeff 21 5.29000000e+02 1.30400000e+00
bond_coeff 22 4.14000000e+02 1.39100000e+00
bond_coeff 23 4.47000000e+02 1.41900000e+00
bond_coeff 24 4.27000000e+02 1.38100000e+00
bond_coeff 25 4.36000000e+02 1.37400000e+00
bond_coeff 26 5.20000000e+02 1.37000000e+00
bond_coeff 27 4.61000000e+02 1.35400000e+00
bond_coeff 28 4.69000000e+02 1.40400000e+00
bond_coeff 29 5.02000000e+02 1.32400000e+00# --- Dummy bond coeffs for unused types 30-69 (required because bond/types=75) ---
bond_coeff 30 0.0 1.0  # UNUSED placeholder
bond_coeff 31 0.0 1.0  # UNUSED placeholder
bond_coeff 32 0.0 1.0  # UNUSED placeholder
bond_coeff 33 0.0 1.0  # UNUSED placeholder
bond_coeff 34 0.0 1.0  # UNUSED placeholder
bond_coeff 35 0.0 1.0  # UNUSED placeholder
bond_coeff 36 0.0 1.0  # UNUSED placeholder
bond_coeff 37 0.0 1.0  # UNUSED placeholder
bond_coeff 38 0.0 1.0  # UNUSED placeholder
bond_coeff 39 0.0 1.0  # UNUSED placeholder
bond_coeff 40 0.0 1.0  # UNUSED placeholder
bond_coeff 41 0.0 1.0  # UNUSED placeholder
bond_coeff 42 0.0 1.0  # UNUSED placeholder
bond_coeff 43 0.0 1.0  # UNUSED placeholder
bond_coeff 44 0.0 1.0  # UNUSED placeholder
bond_coeff 45 0.0 1.0  # UNUSED placeholder
bond_coeff 46 0.0 1.0  # UNUSED placeholder
bond_coeff 47 0.0 1.0  # UNUSED placeholder
bond_coeff 48 0.0 1.0  # UNUSED placeholder
bond_coeff 49 0.0 1.0  # UNUSED placeholder
bond_coeff 50 0.0 1.0  # UNUSED placeholder
bond_coeff 51 0.0 1.0  # UNUSED placeholder
bond_coeff 52 0.0 1.0  # UNUSED placeholder
bond_coeff 53 0.0 1.0  # UNUSED placeholder
bond_coeff 54 0.0 1.0  # UNUSED placeholder
bond_coeff 55 0.0 1.0  # UNUSED placeholder
bond_coeff 56 0.0 1.0  # UNUSED placeholder
bond_coeff 57 0.0 1.0  # UNUSED placeholder
bond_coeff 58 0.0 1.0  # UNUSED placeholder
bond_coeff 59 0.0 1.0  # UNUSED placeholder
bond_coeff 60 0.0 1.0  # UNUSED placeholder
bond_coeff 61 0.0 1.0  # UNUSED placeholder
bond_coeff 62 0.0 1.0  # UNUSED placeholder
bond_coeff 63 0.0 1.0  # UNUSED placeholder
bond_coeff 64 0.0 1.0  # UNUSED placeholder
bond_coeff 65 0.0 1.0  # UNUSED placeholder
bond_coeff 66 0.0 1.0  # UNUSED placeholder
bond_coeff 67 0.0 1.0  # UNUSED placeholder
bond_coeff 68 0.0 1.0  # UNUSED placeholder
bond_coeff 69 0.0 1.0  # UNUSED placeholder
bond_coeff   70   450         0.9572 #voda
bond_coeff 71 283.3 1.511
bond_coeff 72 373.2 1.03
bond_coeff 73 228.89 1.5354
bond_coeff 74 352.86 1.0911
bond_coeff 75 345.25 1.0962

# --- Angle coefficients (DNA bsc1 + water + SPD) ---
angle_coeff 1 1.00000000e+02 1.20500052e+02
angle_coeff 2 1.00000000e+02 1.08230046e+02
angle_coeff 3 1.40000000e+02 1.19900051e+02
angle_coeff 4 4.50000000e+01 1.02600044e+02
angle_coeff 5 5.00000000e+01 1.09500047e+02
angle_coeff 6 3.50000000e+01 1.09500047e+02
angle_coeff 7 6.00000000e+01 1.09500047e+02
angle_coeff 8 7.00000000e+01 1.21200052e+02
angle_coeff 9 5.00000000e+01 1.19100051e+02
angle_coeff 10 5.00000000e+01 1.19700051e+02
angle_coeff 11 6.30000000e+01 1.17000050e+02
angle_coeff 12 5.00000000e+01 1.23300053e+02
angle_coeff 13 7.00000000e+01 1.20100052e+02
angle_coeff 14 5.00000000e+01 1.20000051e+02
angle_coeff 15 3.50000000e+01 1.20000051e+02
angle_coeff 16 7.00000000e+01 1.21500052e+02
angle_coeff 17 7.00000000e+01 1.19300051e+02
angle_coeff 18 7.00000000e+01 1.18600051e+02
angle_coeff 19 7.00000000e+01 1.17600050e+02
angle_coeff 20 7.00000000e+01 1.21600052e+02
angle_coeff 21 7.00000000e+01 1.20500052e+02
angle_coeff 22 8.00000000e+01 1.20900052e+02
angle_coeff 23 8.00000000e+01 1.22500052e+02
angle_coeff 24 4.00000000e+01 1.09500047e+02
angle_coeff 25 7.00000000e+01 1.19700051e+02
angle_coeff 26 6.30000000e+01 1.20700052e+02
angle_coeff 27 8.00000000e+01 1.25300054e+02
angle_coeff 28 7.00000000e+01 1.14100049e+02
angle_coeff 29 8.00000000e+01 1.20600052e+02
angle_coeff 30 7.00000000e+01 1.15400049e+02
angle_coeff 31 5.00000000e+01 1.16800050e+02
angle_coeff 32 7.00000000e+01 1.26400054e+02
angle_coeff 33 7.00000000e+01 1.28800055e+02
angle_coeff 34 5.00000000e+01 1.23050053e+02
angle_coeff 35 7.00000000e+01 1.13900049e+02
angle_coeff 36 7.00000000e+01 1.03800044e+02
angle_coeff 37 7.00000000e+01 1.06200046e+02
angle_coeff 38 7.00000000e+01 1.30000056e+02
angle_coeff 39 8.00000000e+01 1.28800055e+02
angle_coeff 40 7.00000000e+01 1.11300048e+02
angle_coeff 41 7.00000000e+01 1.25200054e+02
angle_coeff 42 5.00000000e+01 1.18000051e+02
angle_coeff 43 7.00000000e+01 1.16000050e+02
angle_coeff 44 7.00000000e+01 1.23300053e+02
angle_coeff 45 7.00000000e+01 1.26200054e+02
angle_coeff 46 7.00000000e+01 1.27700055e+02
angle_coeff 47 7.00000000e+01 1.25800054e+02
angle_coeff 48 7.00000000e+01 1.05400045e+02
angle_coeff 49 7.00000000e+01 1.10400047e+02
angle_coeff 50 6.30000000e+01 1.19200051e+02
angle_coeff 51 7.00000000e+01 1.12200048e+02
angle_coeff 52 7.00000000e+01 1.32400057e+02
angle_coeff 53 7.00000000e+01 1.23500053e+02
angle_coeff 54 7.00000000e+01 1.17300050e+02
angle_coeff 55 5.00000000e+01 1.15450050e+02
angle_coeff 56 7.00000000e+01 1.29100055e+02
angle_coeff 57 6.30000000e+01 1.17300050e+02
angle_coeff 58 7.00000000e+01 1.11000048e+02# --- Dummy angle coeffs for unused types 59-121 (required because angle/types=132) ---
angle_coeff 59 0.0 0.0  # UNUSED placeholder
angle_coeff 60 0.0 0.0  # UNUSED placeholder
angle_coeff 61 0.0 0.0  # UNUSED placeholder
angle_coeff 62 0.0 0.0  # UNUSED placeholder
angle_coeff 63 0.0 0.0  # UNUSED placeholder
angle_coeff 64 0.0 0.0  # UNUSED placeholder
angle_coeff 65 0.0 0.0  # UNUSED placeholder
angle_coeff 66 0.0 0.0  # UNUSED placeholder
angle_coeff 67 0.0 0.0  # UNUSED placeholder
angle_coeff 68 0.0 0.0  # UNUSED placeholder
angle_coeff 69 0.0 0.0  # UNUSED placeholder
angle_coeff 70 0.0 0.0  # UNUSED placeholder
angle_coeff 71 0.0 0.0  # UNUSED placeholder
angle_coeff 72 0.0 0.0  # UNUSED placeholder
angle_coeff 73 0.0 0.0  # UNUSED placeholder
angle_coeff 74 0.0 0.0  # UNUSED placeholder
angle_coeff 75 0.0 0.0  # UNUSED placeholder
angle_coeff 76 0.0 0.0  # UNUSED placeholder
angle_coeff 77 0.0 0.0  # UNUSED placeholder
angle_coeff 78 0.0 0.0  # UNUSED placeholder
angle_coeff 79 0.0 0.0  # UNUSED placeholder
angle_coeff 80 0.0 0.0  # UNUSED placeholder
angle_coeff 81 0.0 0.0  # UNUSED placeholder
angle_coeff 82 0.0 0.0  # UNUSED placeholder
angle_coeff 83 0.0 0.0  # UNUSED placeholder
angle_coeff 84 0.0 0.0  # UNUSED placeholder
angle_coeff 85 0.0 0.0  # UNUSED placeholder
angle_coeff 86 0.0 0.0  # UNUSED placeholder
angle_coeff 87 0.0 0.0  # UNUSED placeholder
angle_coeff 88 0.0 0.0  # UNUSED placeholder
angle_coeff 89 0.0 0.0  # UNUSED placeholder
angle_coeff 90 0.0 0.0  # UNUSED placeholder
angle_coeff 91 0.0 0.0  # UNUSED placeholder
angle_coeff 92 0.0 0.0  # UNUSED placeholder
angle_coeff 93 0.0 0.0  # UNUSED placeholder
angle_coeff 94 0.0 0.0  # UNUSED placeholder
angle_coeff 95 0.0 0.0  # UNUSED placeholder
angle_coeff 96 0.0 0.0  # UNUSED placeholder
angle_coeff 97 0.0 0.0  # UNUSED placeholder
angle_coeff 98 0.0 0.0  # UNUSED placeholder
angle_coeff 99 0.0 0.0  # UNUSED placeholder
angle_coeff 100 0.0 0.0  # UNUSED placeholder
angle_coeff 101 0.0 0.0  # UNUSED placeholder
angle_coeff 102 0.0 0.0  # UNUSED placeholder
angle_coeff 103 0.0 0.0  # UNUSED placeholder
angle_coeff 104 0.0 0.0  # UNUSED placeholder
angle_coeff 105 0.0 0.0  # UNUSED placeholder
angle_coeff 106 0.0 0.0  # UNUSED placeholder
angle_coeff 107 0.0 0.0  # UNUSED placeholder
angle_coeff 108 0.0 0.0  # UNUSED placeholder
angle_coeff 109 0.0 0.0  # UNUSED placeholder
angle_coeff 110 0.0 0.0  # UNUSED placeholder
angle_coeff 111 0.0 0.0  # UNUSED placeholder
angle_coeff 112 0.0 0.0  # UNUSED placeholder
angle_coeff 113 0.0 0.0  # UNUSED placeholder
angle_coeff 114 0.0 0.0  # UNUSED placeholder
angle_coeff 115 0.0 0.0  # UNUSED placeholder
angle_coeff 116 0.0 0.0  # UNUSED placeholder
angle_coeff 117 0.0 0.0  # UNUSED placeholder
angle_coeff 118 0.0 0.0  # UNUSED placeholder
angle_coeff 119 0.0 0.0  # UNUSED placeholder
angle_coeff 120 0.0 0.0  # UNUSED placeholder
angle_coeff 121 0.0 0.0  # UNUSED placeholder
angle_coeff  122    55          104.52  #voda
angle_coeff 123 64.2 114.21005
angle_coeff 124 48.6 108.01005
angle_coeff 125 45.9 110.11005
angle_coeff 126 59.87 112.63005
angle_coeff 127 43.27 109.68005
angle_coeff 128 43.17 110.28005
angle_coeff 129 62.6 109.66005
angle_coeff 130 40.6 108.30005
angle_coeff 131 35.63 109.79005
angle_coeff 132 35.8 107.73005

# --- Dihedral coefficients (DNA bsc1 hybrid + SPD) ---
dihedral_coeff 1 multi/harmonic 3.83333341e-01 -1.15000002e+00 0.00000000e+00 1.53333337e+00 0.00000000e+00
dihedral_coeff 2 charmm 1.07993301e+00 1 297 0
dihedral_coeff 3 charmm 3.19016993e-01 2 200 0
dihedral_coeff 4 charmm 5.48359943e-02 3 151 0
dihedral_coeff 5 multi/harmonic 2.50000000e-01 -7.50000000e-01 0.00000000e+00 1.00000000e+00 0.00000000e+00
dihedral_coeff 6 charmm 3.21859011e-01 1 65 0
dihedral_coeff 7 charmm 5.44600000e-01 2 5 0
dihedral_coeff 8 charmm 7.97144001e-01 3 295 0
dihedral_coeff 9 multi/harmonic 2.50000000e-01 2.50000000e-01 0.00000000e+00 0.00000000e+00 0.00000000e+00
dihedral_coeff 10 multi/harmonic 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00
dihedral_coeff 11 multi/harmonic 1.55555545e-01 -4.66666635e-01 0.00000000e+00 6.22222180e-01 0.00000000e+00
dihedral_coeff 12 charmm 1.00000000e-01 2 180 0
dihedral_coeff 13 multi/harmonic 3.83000000e-01 -1.14900000e+00 0.00000000e+00 1.53200000e+00 0.00000000e+00
dihedral_coeff 14 charmm 1.20000000e+00 1 38 0
dihedral_coeff 15 charmm 9.00000000e-01 3 -2 0
dihedral_coeff 16 multi/harmonic 0.00000000e+00 0.00000000e+00 1.30000000e+00 0.00000000e+00 0.00000000e+00
dihedral_coeff 17 charmm 1.10000000e+00 2 180 0
dihedral_coeff 18 charmm 1.05000000e+01 2 180 0
dihedral_coeff 19 charmm 1.03000000e+00 1 184 0
dihedral_coeff 20 charmm 1.52000000e+00 2 7 0
dihedral_coeff 21 charmm 2.60000000e-01 3 209 0
dihedral_coeff 22 charmm 1.85000000e+00 2 180 0
dihedral_coeff 23 charmm 6.65000000e+00 2 180 0
dihedral_coeff 24 charmm 1.00000000e+00 2 180 0
dihedral_coeff 25 charmm 4.00000000e+00 2 180 0
dihedral_coeff 26 charmm 2.55000000e+00 2 180 0
dihedral_coeff 27 charmm 2.40000000e+00 2 180 0
dihedral_coeff 28 charmm 1.45000000e+00 2 180 0
dihedral_coeff 29 charmm 4.80000000e+00 2 180 0
dihedral_coeff 30 charmm 1.17804001e+00 1 190 0
dihedral_coeff 31 charmm 9.21020076e-02 2 295 0
dihedral_coeff 32 charmm 9.62829995e-01 3 348 0
dihedral_coeff 33 multi/harmonic 1.60000000e-01 -4.80000000e-01 0.00000000e+00 6.40000000e-01 0.00000000e+00
dihedral_coeff 34 multi/harmonic 3.83300000e-01 -1.14990000e+00 0.00000000e+00 1.53320000e+00 0.00000000e+00
dihedral_coeff 35 charmm 1.20000000e+00 1 322 0
dihedral_coeff 36 multi/harmonic 0.00000000e+00 0.00000000e+00 2.35000000e+00 0.00000000e+00 0.00000000e+00
dihedral_coeff 37 multi/harmonic 1.44000000e-01 -4.32000000e-01 0.00000000e+00 5.76000000e-01 0.00000000e+00
dihedral_coeff 38 charmm 1.85180999e-01 1 31 0
dihedral_coeff 39 charmm 1.25653100e+00 2 351 0
dihedral_coeff 40 charmm 3.54858007e-01 3 357 0
dihedral_coeff 41 charmm 9.90000000e-01 1 188 0
dihedral_coeff 42 charmm 1.67000000e+00 2 4 0
dihedral_coeff 43 charmm 1.70000000e-01 3 210 0
dihedral_coeff 44 multi/harmonic 1.15000000e+00 1.15000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00
dihedral_coeff 45 charmm 3.80000000e-01 3 180 0
dihedral_coeff 46 charmm 1.35000000e+00 2 180 0
dihedral_coeff 47 charmm 2.17500000e+00 2 180 0
dihedral_coeff 48 multi/harmonic 3.00000000e-01 -9.00000000e-01 0.00000000e+00 1.20000000e+00 0.00000000e+00
dihedral_coeff 49 charmm 8.10000000e-01 1 87 0
dihedral_coeff 50 charmm 1.73000000e+00 2 4 0
dihedral_coeff 51 charmm 4.40000000e-01 3 219 0
dihedral_coeff 52 charmm 1.70000000e+00 2 180 0
dihedral_coeff 53 charmm 5.45000000e+00 2 180 0
dihedral_coeff 54 charmm 0.00000000e+00 6 180 0
dihedral_coeff 55 charmm 1.00000000e+01 2 180 0
dihedral_coeff 56 charmm 1.65000000e+00 2 180 0
dihedral_coeff 57 charmm 3.00000000e+00 2 180 0
dihedral_coeff 58 charmm 4.15000000e+00 2 180 0
dihedral_coeff 59 charmm 1.50000000e+00 2 180 0
dihedral_coeff 60 charmm 9.10000000e-01 1 120 0
dihedral_coeff 61 charmm 1.91000000e+00 2 0 0
dihedral_coeff 62 charmm 4.10000000e-01 3 225 0
dihedral_coeff 63 charmm 3.50000000e+00 2 180 0
dihedral_coeff 64 charmm 6.80000000e+00 2 180 0
dihedral_coeff   65  charmm   2.550000  2  180  0.0
dihedral_coeff   66  charmm   2.400000  2  180  0.0
dihedral_coeff   67  charmm   1.500000  2  180  0.0
dihedral_coeff   68  charmm   4.800000  2  180  0.0
dihedral_coeff   69  charmm   5.450000  2  180  0.0
dihedral_coeff   70  charmm   1.650000  2  180  0.0
dihedral_coeff   71  charmm   4.150000  2  180  0.0
dihedral_coeff   72  charmm   1.700000  2  180  0.0
dihedral_coeff   73  charmm  10.000000  2  180  0.0
dihedral_coeff   74  charmm   1.850000  2  180  0.0
dihedral_coeff   75  charmm   6.800000  2  180  0.0
dihedral_coeff   76  charmm   0.155554  3    0  0.0
dihedral_coeff   77  charmm   0.166666  3    0  0.0
dihedral_coeff   78  charmm   0.383334  3    0  0.0
dihedral_coeff   79  charmm   0.333334  3    0  0.0
dihedral_coeff   80  charmm   1.675000  2  180  0.0
dihedral_coeff   81  charmm   6.525000  2  180  0.0
dihedral_coeff   82  charmm   5.150000  2  180  0.0
dihedral_coeff   83  charmm   5.375000  2  180  0.0
dihedral_coeff   84  charmm   1.400000  2  180  0.0
dihedral_coeff   85  charmm   1.525000  2  180  0.0
dihedral_coeff   86  charmm   2.325000  2  180  0.0
dihedral_coeff   87  charmm   5.000000  2  180  0.0
dihedral_coeff 88 multi/harmonic 0.8 -2.4 0 3.2 0
dihedral_coeff 89 multi/harmonic 0.15555555 -0.46666663 0 0.62222218 0
dihedral_coeff 90 multi/harmonic 0.52 -1.56 0 2.08 0
dihedral_coeff 91 multi/harmonic 0.13 -0.39 0 0.52 0
dihedral_coeff 92 multi/harmonic 0.12 -0.36 0 0.48 0

# --- Improper coefficients (unchanged; DNA/SPD have none) ---
#improper_coeff    1     1.100000 -1  2  # phase 180
#improper_coeff    2     1.000000 -1  2  # phase 180
#improper_coeff    3    10.500000 -1  2  # phase 180

