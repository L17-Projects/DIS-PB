#!/usr/bin/env bash
set -euo pipefail

mkdir -p colvars_windows_3dna

python3 - <<'PY'

# ============================================================
# 3-DNA umbrella grid
# ============================================================

rvals = [22.0, 24.0, 26.0, 28.0, 30.0]
angles = [50.0, 60.0, 70.0, 80.0, 90.0, 100.0]

# restraint strengths
kr = 5.0          # kcal/mol/A^2
ktheta = 0.05     # kcal/mol/deg^2


# ============================================================
# DNA atom ranges
#
# DNA1: molecule 13500
# DNA2: molecule 13501
# DNA3: molecule 13502
#
# 634 atoms per DNA
# ============================================================

dna1 = "40957-41590"
dna2 = "41591-42224"
dna3 = "42225-42858"


count = 0

for r12 in rvals:
    for r13 in rvals:
        for theta in angles:

            fname = (
                f"colvars_windows_3dna/"
                f"colvars_r12_{r12:.1f}_r13_{r13:.1f}_th_{theta:.1f}.in"
            )

            with open(fname, "w") as f:

                f.write(f"""colvarsTrajFrequency 100
colvarsRestartFrequency 1000


# ============================================================
# DNA1-DNA2 distance
# ============================================================

colvar {{
  name r12
  width 1.0

  distance {{
    group1 {{
      atomNumbersRange {dna1}
    }}

    group2 {{
      atomNumbersRange {dna2}
    }}
  }}
}}


# ============================================================
# DNA1-DNA3 distance
# ============================================================

colvar {{
  name r13
  width 1.0

  distance {{
    group1 {{
      atomNumbersRange {dna1}
    }}

    group2 {{
      atomNumbersRange {dna3}
    }}
  }}
}}


# ============================================================
# Geometric angle DNA2-DNA1-DNA3
#
# DNA1 = central / vertex group
# ============================================================

colvar {{
  name theta213
  width 1.0

  angle {{
    group1 {{
      atomNumbersRange {dna2}
    }}

    group2 {{
      atomNumbersRange {dna1}
    }}

    group3 {{
      atomNumbersRange {dna3}
    }}
  }}
}}


# ============================================================
# Harmonic restraints
# ============================================================

harmonic {{
  colvars r12
  centers {r12:.1f}
  forceConstant {kr:.3f}
}}

harmonic {{
  colvars r13
  centers {r13:.1f}
  forceConstant {kr:.3f}
}}

harmonic {{
  colvars theta213
  centers {theta:.1f}
  forceConstant {ktheta:.4f}
}}
""")

            count += 1


print(f"Wrote {count} 3-DNA colvars files.")
PY
