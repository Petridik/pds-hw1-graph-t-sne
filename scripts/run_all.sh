#!/bin/bash
# run_all.sh -- build the four versions and time them; works on Linux and macOS.
#
# Run from the repo root:
#   MACHINE=codespace-2 bash scripts/run_all.sh
#   MACHINE=mac-m2       bash scripts/run_all.sh
#
# Options (environment variables):
#   MACHINE   name of the results folder        (default: <os>-<cpus>cpu)
#   GRAPHS    graphs to time                    (default: k49_norm_10NN com-Amazon)
#   THREADS   thread counts                     (default: 1 2 4 ... up to the cpus)
#   REPS      repetitions of each run           (default: 5)
#   COOLDOWN  seconds of pause between runs     (default: 0 on Linux, 2 on macOS)
#   LSWEEP    1 = also sweep the tree depth L   (default: 1)
#   SAVE      1 = save beta, Fattr, Frep, Z of the sequential version
#               to results/output                (default: 1)
#
# Output in results/$MACHINE/: timings.csv, lsweep.csv, machine.txt
set -e
cd "$(dirname "$0")/.."

OS=$(uname -s)
if [ "$OS" = Darwin ]; then
    NCPU=$(sysctl -n hw.ncpu)
    BREW=$(brew --prefix)
    GCC=$(ls "$BREW"/bin/gcc-[0-9]* | tail -1)              # Homebrew gcc (Apple clang has no OpenMP)
    CILK=${CILK_CLANG:-$HOME/opencilk/bin/clang}
    EXTRA="-I$BREW/include -L$BREW/lib"
    CILK_EXTRA="$EXTRA -isysroot $(xcrun --show-sdk-path)"
    DEFAULT_COOLDOWN=2
else
    NCPU=$(nproc)
    GCC=gcc
    CILK=${CILK_CLANG:-clang}
    EXTRA=""
    CILK_EXTRA=""
    DEFAULT_COOLDOWN=0
fi

MACHINE=${MACHINE:-$OS-${NCPU}cpu}
GRAPHS=${GRAPHS:-"k49_norm_10NN com-Amazon"}
REPS=${REPS:-5}
COOLDOWN=${COOLDOWN:-$DEFAULT_COOLDOWN}
LSWEEP=${LSWEEP:-1}
if [ -z "$THREADS" ]; then
    THREADS=""
    t=1
    while [ $t -lt "$NCPU" ]; do THREADS="$THREADS $t"; t=$((t * 2)); done
    THREADS="$THREADS $NCPU"
fi

OUT=results/$MACHINE
mkdir -p "$OUT"

# ---------- build ----------
echo "== build"
cd src
COMMON="-O3 -Wall -I../starter ../starter/data.c $EXTRA -lmatio -lm"
"$GCC" tsne_seq.c      -o tsne_seq      $COMMON
"$GCC" tsne_omp.c      -o tsne_omp      $COMMON -fopenmp
"$GCC" tsne_pthreads.c -o tsne_pthreads $COMMON -pthread
"$CILK" -O3 -Wall -fopencilk -I../starter tsne_cilk.c ../starter/data.c $CILK_EXTRA -lmatio -lm -o tsne_cilk
cd ..

# ---------- machine description ----------
{
    echo "machine: $MACHINE"
    date
    if [ "$OS" = Darwin ]; then
        sw_vers
        sysctl -n machdep.cpu.brand_string
        echo "performance cores: $(sysctl -n hw.perflevel0.physicalcpu)"
        echo "efficiency cores:  $(sysctl -n hw.perflevel1.physicalcpu)"
        echo "memory: $(( $(sysctl -n hw.memsize) / 1073741824 )) GB"
    else
        lscpu | grep -E 'Model name|^CPU\(s\)|Thread|Core|Socket|L1d|L2|L3'
        free -h | head -2
    fi
    echo "gcc:   $("$GCC" --version | head -1)"
    echo "clang: $("$CILK" --version | head -1)"
} > "$OUT/machine.txt"
cat "$OUT/machine.txt"

# ---------- one run -> one CSV line ----------
# The program prints:  time  P a s, attraction b s, tree c s, mass d s, walk e s
#                      error beta e, Fattr f, Frep g, Z h
#                      direct O(n^2): x s, ...   (k49 only)
run() {   # version graph threads rep L
    local v=$1 g=$2 t=$3 r=$4 L=$5 out
    out=$(OMP_NUM_THREADS=$t CILK_NWORKERS=$t NTHREADS=$t ./src/tsne_$v data/$g $L)
    echo "$out" | awk -v m="$MACHINE" -v v="$v" -v g="$g" -v t="$t" -v r="$r" -v L="$L" '
        $1 == "time"   { P = $3; A = $6; T = $9; M = $12; W = $15 }
        $1 == "error"  { gsub(",", ""); eb = $3; ea = $5; er = $7; ez = $9 }
        $1 == "direct" { D = $3 }
        END { printf "%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n",
                     m, v, g, t, r, L, P, A, T, M, W, (D == "" ? "" : D), eb, ea, er, ez }'
    sleep "$COOLDOWN"
}
HEADER="machine,version,graph,threads,rep,L,P,attraction,tree,mass,walk,direct,err_beta,err_Fattr,err_Frep,err_Z"

# ---------- tree depth sweep (sequential; not on DBLP, which we predict first) ----------
if [ "$LSWEEP" = 1 ]; then
    echo "== L sweep"
    echo "$HEADER" > "$OUT/lsweep.csv"
    for g in k49_norm_10NN com-Amazon; do
        for L in 5 6 7 8 9 10; do
            for r in 1 2 3; do
                run seq "$g" 1 "$r" "$L" | tee -a "$OUT/lsweep.csv"
            done
        done
    done
fi

# ---------- timings ----------
echo "== timings: graphs [$GRAPHS], threads [$THREADS], $REPS reps"
CSV=$OUT/timings.csv
[ -f "$CSV" ] || echo "$HEADER" > "$CSV"           # append, so DBLP can be added later
for g in $GRAPHS; do
    for r in $(seq 1 "$REPS"); do
        run seq "$g" 1 "$r" 8 | tee -a "$CSV"
        for v in omp cilk pthreads; do
            for t in $THREADS; do
                run "$v" "$g" "$t" "$r" 8 | tee -a "$CSV"
            done
        done
    done
done
# ---------- save beta, Fattr, Frep, Z (sequential version) ----------
if [ "${SAVE:-1}" = 1 ]; then
    for g in $GRAPHS; do
        OUTDIR=results/output ./src/tsne_seq data/$g > /dev/null
    done
fi
echo "== done: $OUT (results of the sequential version in results/output)"