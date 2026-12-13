#!/bin/bash
set -euo pipefail
OUTDIR="colvars_bridge_final"
mkdir -p "$OUTDIR"
windows=(
    "23.0 22.0 90.0"
    "23.0 26.0 90.0"
    "23.0 30.0 90.0"
    "25.0 26.0 90.0"
    "26.0 23.0 90.0"
    "26.0 29.0 90.0"
    "27.0 28.0 90.0"
    "28.0 29.0 90.0"
    "29.0 26.0 90.0"
    "29.0 28.0 90.0"
    "29.0 30.0 90.0"
    "30.0 23.0 90.0"
)
for w in "${windows[@]}"; do
    read -r R12 R13 TH <<< "$w"
    FILE="${OUTDIR}/colvars_r12_${R12}_r13_${R13}_th_${TH}.in"
    cat > "$FILE" << EOF
colvarsTrajFrequency 100

colvar {
    name r12
    width 1.0
    distance {
        group1 {
            atomNumbersRange 40957-41590
        }
        group2 {
            atomNumbersRange 41591-42224
        }
    }
}
colvar {
    name r13
    width 1.0
    distance {
        group1 {
            atomNumbersRange 40957-41590
        }
        group2 {
            atomNumbersRange 42225-42858
        }
    }
}
colvar {
    name theta213
    width 1.0
    angle {
        group1 {
            atomNumbersRange 41591-42224
        }
        group2 {
            atomNumbersRange 40957-41590
        }
        group3 {
            atomNumbersRange 42225-42858
        }
    }
}
harmonic {
    colvars r12
    centers ${R12}
    forceConstant 5.0
}
harmonic {
    colvars r13
    centers ${R13}
    forceConstant 5.0
}
harmonic {
    colvars theta213
    centers ${TH}
    forceConstant 0.05
}
EOF
    echo "Created $FILE"
done
