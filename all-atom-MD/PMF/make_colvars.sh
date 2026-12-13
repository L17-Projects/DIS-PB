#!/usr/bin/env bash
set -euo pipefail

mkdir -p colvars_windows

python3 - <<'PY'
start = 40.0 #51.0
stop  = 20.0
step  = 0.5
k     = 5.0

vals = []
x = start
while x >= stop - 1e-9:
    vals.append(round(x, 1))
    x -= step

for c in vals:
    fname = f"colvars_windows/colvars_{c:.1f}.in"
    with open(fname, "w") as f:
        f.write(f"""colvarsTrajFrequency 100
colvarsRestartFrequency 1000

colvar {{
  name d_dna
  width 1.0

  distance {{
    group1 {{
      atomNumbersRange 27305-27938
    }}
    group2 {{
      atomNumbersRange 27939-28572
    }}
  }}
}}

harmonic {{
  colvars d_dna
  centers {c:.1f}
  forceConstant {k:.1f}
}}
""")
print(f"Wrote {len(vals)} colvars files.")
PY
