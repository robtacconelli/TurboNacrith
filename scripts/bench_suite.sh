#!/usr/bin/env bash
# TurboNacrith benchmark suite: official timings in ONE scripted session on an idle machine.
#
# For every input file, device and stream count it compresses and decompresses REPS times,
# checks that the decompressed bytes equal the input, and appends one JSON object per run to
# OUT/results.jsonl: commit, binary hash, device and adapter, stream count, sizes, bpb, wall
# time measured here, the tool's own times (model load, coding, model / coder / host split),
# and the state of the machine before and after the run (load average, GPU utilisation,
# temperature and memory, CPU governor). At the end it prints a summary table (medians) and
# writes it to OUT/summary.md.
#
# Non-interactive. Resumable: a run already in results.jsonl with status "ok" is skipped, so
# the same command line can be started again after an interruption.
#
#   scripts/bench_suite.sh                         # alice29 + 1 MB of enwik8, gpu and cpu, streams 1 8 32 64, 3 repetitions
#   scripts/bench_suite.sh --dry-run               # print the plan, run nothing
#   scripts/bench_suite.sh --files "a.txt b.txt" --devices "gpu:nvidia cpu" --streams "default 1 32" --reps 5
#   scripts/bench_suite.sh --summary --out DIR     # only rebuild the summary of an earlier session
#   scripts/bench_suite.sh --refs general          # also gzip, bzip2, xz, zstd, brotli (see REFERENCE SYSTEMS below)
#
# Options (each also as an environment variable of the name in brackets):
#   --files "F..."     input files [FILES]; default: $ALICE (else $TN_TEST_TEXT) and the first 1,000,000 bytes of $ENWIK8
#   --devices "D..."   values of `tn --device` [DEVICES]; default "gpu cpu"; a GPU device is skipped if `tn devices` lists no hardware adapter
#   --streams "S..."   stream counts [STREAMS]; default "1 8 32 64"; N forces N streams per block, "default" uses the tool's own rule
#   --reps N           repetitions per configuration [REPS]; default 3; the summary reports the median
#   --out DIR          where results go [OUT]; default bench-results/<UTC time> in the repository
#   --tn PATH          the tn binary [TN]; default $CARGO_TARGET_DIR/release/tn, else target/release/tn
#   --lock FILE        lock held for the whole session [LOCK]; default $TN_GPU_LOCK if set; --no-lock disables
#   --max-load X       wait before each run until the 1-minute load average is below X [MAX_LOAD]; default: do not wait, only record
#   --refs "R..."      reference systems to run as well [REFS]: general, cuda, nacrith, tnpy; default none
#   --extra "ARGS"     extra arguments for `tn compress` [EXTRA], e.g. "--att16"
#   --keep             keep the compressed files of every repetition (default: one per configuration)
#
# Needs: bash 4+, python3 (JSON and medians), and for the machine state nvidia-smi (optional).

set -u
unset DISPLAY XAUTHORITY

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
[ -n "${TN_DEV_ENV:-}" ] && . "$TN_DEV_ENV"   # optional: toolchain, TMPDIR, TURBONACRITH_MODEL_DIR (see scripts/README.md)
ALICE=${ALICE:-${TN_TEST_TEXT:-}}
ENWIK8=${ENWIK8:-}
FILES=${FILES:-}
DEVICES=${DEVICES:-gpu cpu}
STREAMS=${STREAMS:-1 8 32 64}
REPS=${REPS:-3}
OUT=${OUT:-}
TN=${TN:-}
LOCK=${LOCK-${TN_GPU_LOCK:-}}
MAX_LOAD=${MAX_LOAD:-}
REFS=${REFS:-}
EXTRA=${EXTRA:-}
KEEP=0
DRY=0
SUMMARY_ONLY=0

while [ $# -gt 0 ]; do
  case "$1" in
    --files) FILES=$2; shift 2 ;;
    --devices) DEVICES=$2; shift 2 ;;
    --streams) STREAMS=$2; shift 2 ;;
    --reps) REPS=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    --tn) TN=$2; shift 2 ;;
    --lock) LOCK=$2; shift 2 ;;
    --no-lock) LOCK=; shift ;;
    --max-load) MAX_LOAD=$2; shift 2 ;;
    --refs) REFS=$2; shift 2 ;;
    --extra) EXTRA=$2; shift 2 ;;
    --keep) KEEP=1; shift ;;
    --dry-run) DRY=1; shift ;;
    --summary) SUMMARY_ONLY=1; shift ;;
    -h|--help) sed -n '2,36p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "bench_suite: unknown option $1 (see --help)" >&2; exit 2 ;;
  esac
done

if [ -z "$TN" ]; then
  if [ -n "${CARGO_TARGET_DIR:-}" ] && [ -x "$CARGO_TARGET_DIR/release/tn" ]; then TN=$CARGO_TARGET_DIR/release/tn; else TN=$ROOT/target/release/tn; fi
fi
[ -n "$OUT" ] || OUT=$ROOT/bench-results/$(date -u +%Y%m%dT%H%M%SZ)
RESULTS=$OUT/results.jsonl
WORK=$OUT/work

# ---------------------------------------------------------------------------------------
# summary: medians per (system, file, device, streams)
# ---------------------------------------------------------------------------------------
summary() {
  [ -s "$RESULTS" ] || { echo "bench_suite: no results in $RESULTS" >&2; return 1; }
  python3 -I - "$RESULTS" "$OUT/summary.md" <<'PY'
import json, statistics, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
runs = [r for r in rows if r.get("kind") == "run" and r.get("status") == "ok"]
bad = [r for r in rows if r.get("kind") == "run" and r.get("status") != "ok"]
groups = {}
for r in runs:
    groups.setdefault((r["system"], r["file"], r["device"], str(r["streams"])), {}).setdefault(r["op"], []).append(r)
def med(rs, key):
    v = [x[key] for x in rs if isinstance(x.get(key), (int, float))]
    return statistics.median(v) if v else None
def f(x, nd=2):
    return "" if x is None else f"{x:,.{nd}f}"
# the same file and stream count must give the same bytes on every device
ident, ident_devs = {}, {}
for r in runs:
    if r["system"] == "tn" and r["op"] == "compress":
        ident.setdefault((r["file"], str(r["streams"])), set()).add(r.get("compressed_sha256"))
        ident_devs.setdefault((r["file"], str(r["streams"])), set()).add(r["device"])
out = []
out.append("| system | file | device | streams | bytes | compressed | bpb | compress s (median) | compress tok/s | decompress s (median) | decompress tok/s | runs | round trip | same bytes on all devices | load before (max) |")
out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
def order(k):
    s = k[3]
    return (k[1], k[0] != "tn", k[0], k[2], int(s) if s.isdigit() else -1)
for k in sorted(groups, key=order):
    g = groups[k]
    c, d = g.get("compress", []), g.get("decompress", [])
    any_ = (c or d)[0]
    sizes = {x.get("compressed_bytes") for x in c}
    rt = [x.get("roundtrip_ok") for x in d]
    same = ""
    if k[0] == "tn":
        s = ident.get((k[1], k[3]), set())
        same = ("yes" if len(s) == 1 else "NO") if len(ident_devs.get((k[1], k[3]), ())) > 1 else "one device only"
    loads = [x["before"]["load1"] for x in c + d if x.get("before", {}).get("load1") is not None]
    out.append("| " + " | ".join([
        k[0], k[1], any_.get("engine") or k[2], k[3],
        f(any_.get("original_bytes"), 0),
        "/".join(f(s, 0) for s in sorted(x for x in sizes if x is not None)),
        f(med(c, "bpb"), 4),
        f(med(c, "wall_secs")), f(med(c, "tokens_per_sec"), 0),
        f(med(d, "wall_secs")), f(med(d, "tokens_per_sec"), 0),
        f"{len(c)}+{len(d)}",
        ("ok" if rt and all(rt) else ("FAILED" if rt else "")),
        same,
        f(max(loads), 2) if loads else "",
    ]) + " |")
sess = [r for r in rows if r.get("kind") == "session"]
head = []
if sess:
    s = sess[-1]
    head.append(f"commit {s.get('commit')}{' (uncommitted changes)' if s.get('dirty') else ''}, tn sha256 {str(s.get('tn_sha256'))[:16]}, {s.get('cpu')}, governor {s.get('governor')}, GPU {s.get('gpu')}, kernel {s.get('kernel')}")
head.append("wall = whole command including model load; tok/s = tokens / coding time reported by the tool; bpb = compressed bytes x 8 / original bytes (whole file).")
if bad:
    head.append(f"{len(bad)} run(s) FAILED: " + ", ".join(sorted({r['key'] for r in bad})[:8]))
text = "\n".join(head) + "\n\n" + "\n".join(out) + "\n"
open(sys.argv[2], "w").write(text)
print(text)
PY
}

if [ "$SUMMARY_ONLY" = 1 ]; then summary; exit $?; fi

# ---------------------------------------------------------------------------------------
# inputs and plan
# ---------------------------------------------------------------------------------------
[ -x "$TN" ] || { echo "bench_suite: no tn binary at $TN (build with cargo build --release, or pass --tn)" >&2; exit 2; }
command -v python3 >/dev/null || { echo "bench_suite: python3 is needed" >&2; exit 2; }
mkdir -p "$WORK/inputs" || exit 2

if [ -z "$FILES" ]; then
  [ -f "$ALICE" ] && FILES="$ALICE"
  if [ -f "$ENWIK8" ]; then
    [ -s "$WORK/inputs/enwik8_1M" ] || head -c 1000000 "$ENWIK8" > "$WORK/inputs/enwik8_1M"
    FILES="$FILES $WORK/inputs/enwik8_1M"
  fi
  # larger inputs for the paper: uncomment, or pass --files
  # [ -f "$ENWIK8" ] && { [ -s "$WORK/inputs/enwik8_10M" ] || head -c 10000000 "$ENWIK8" > "$WORK/inputs/enwik8_10M"; FILES="$FILES $WORK/inputs/enwik8_10M"; }
  # [ -f "$ENWIK8" ] && FILES="$FILES $ENWIK8"
fi
[ -n "$FILES" ] || { echo "bench_suite: no input files (pass --files)" >&2; exit 2; }
for f in $FILES; do [ -f "$f" ] || { echo "bench_suite: input $f not found" >&2; exit 2; }; done

DEVLIST=$("$TN" devices 2>/dev/null)
have_hw_gpu() { echo "$DEVLIST" | grep -E '^gpu[:#]' | grep -Eqv ' Software '; }
USE_DEVICES=
for d in $DEVICES; do
  case "$d" in
    gpu*) if have_hw_gpu || [ "$d" != gpu ]; then USE_DEVICES="$USE_DEVICES $d"; else echo "bench_suite: no hardware GPU adapter, skipping device '$d'" >&2; fi ;;
    *) USE_DEVICES="$USE_DEVICES $d" ;;
  esac
done

COMMIT=$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo unknown)
DIRTY=$([ -n "$(git -C "$ROOT" status --porcelain 2>/dev/null | grep -v '^??')" ] && echo 1 || echo 0)
TN_SHA=$(sha256sum "$TN" | cut -d' ' -f1)
GOVERNOR=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo unknown)
CPU_MODEL=$(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2- | sed 's/^ *//')
[ -n "$CPU_MODEL" ] || CPU_MODEL=$(uname -m)
THREADS=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 0)
GPU_NAME=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | head -1)

echo "bench_suite: tn $TN (commit ${COMMIT:0:12}$([ "$DIRTY" = 1 ] && echo ', uncommitted changes'))"
echo "bench_suite: files:$(for f in $FILES; do printf ' %s' "$(basename "$f")"; done); devices:$USE_DEVICES; streams: $STREAMS; repetitions: $REPS; refs: ${REFS:-none}"
echo "bench_suite: results in $RESULTS"
if [ "$DRY" = 1 ]; then
  n=0
  for f in $FILES; do for d in $USE_DEVICES; do for s in $STREAMS; do for r in $(seq 1 "$REPS"); do
    echo "  would run: $(basename "$f")  device $d  streams $s  repetition $r  (compress, decompress, compare)"; n=$((n+1))
  done; done; done; done
  for ref in $REFS; do echo "  would run reference system: $ref on every file, $REPS repetition(s)"; done
  echo "bench_suite: $n tn run pairs planned; nothing was run (--dry-run)"
  exit 0
fi

# one lock for the whole session: nobody else who honours it measures or disturbs meanwhile
if [ -n "$LOCK" ] && [ -d "$(dirname "$LOCK")" ]; then
  exec 9>>"$LOCK"
  echo "bench_suite: waiting for the lock $LOCK"
  flock 9
fi

# ---------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------
snapshot() { # one JSON object describing the machine right now
  local gpu
  gpu=$(nvidia-smi --query-gpu=utilization.gpu,temperature.gpu,memory.used,memory.total,power.draw --format=csv,noheader,nounits 2>/dev/null | head -1)
  python3 -I -c '
import json, sys, time
load = open("/proc/loadavg").read().split()[:3]
g = [x.strip() for x in sys.argv[1].split(",")] if sys.argv[1] else []
def num(i):
    try: return float(g[i])
    except Exception: return None
print(json.dumps({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "load1": float(load[0]), "load5": float(load[1]), "load15": float(load[2]),
  "gpu_util_pct": num(0), "gpu_temp_c": num(1), "gpu_mem_used_mib": num(2), "gpu_mem_total_mib": num(3), "gpu_power_w": num(4)}))' "$gpu"
}

wait_for_idle() {
  [ -n "$MAX_LOAD" ] || return 0
  while python3 -I -c 'import sys; sys.exit(0 if float(open("/proc/loadavg").read().split()[0]) >= float(sys.argv[1]) else 1)' "$MAX_LOAD"; do sleep 5; done
}

done_ok() { # key -> true if results.jsonl has an ok run with this key
  [ -s "$RESULTS" ] && grep -F "\"key\": \"$1\"" "$RESULTS" | grep -Fq '"status": "ok"'
}

record() { # key system file device streams rep op status wall before after stats_file [extra json]
  python3 -I - "$@" >> "$RESULTS" <<'PY'
import json, os, sys
key, system, file, device, streams, rep, op, status, wall, before, after, stats = sys.argv[1:13]
extra = json.loads(sys.argv[13]) if len(sys.argv) > 13 and sys.argv[13] else {}
r = {"kind": "run", "key": key, "status": status, "system": system, "file": os.path.basename(file), "device": device,
     "streams": int(streams) if streams.isdigit() else streams, "rep": int(rep), "op": op}
if stats and os.path.exists(stats):
    try: r.update(json.load(open(stats)))
    except Exception as e: r["stats_error"] = str(e)
r["op"] = op
r["tool_wall_secs"] = r.get("wall_secs")
r["wall_secs"] = float(wall)
r["before"] = json.loads(before)
r["after"] = json.loads(after)
r.update(extra)
r.update({"commit": os.environ["COMMIT"], "dirty": os.environ["DIRTY"] == "1", "tn_sha256": os.environ["TN_SHA"], "governor": os.environ["GOVERNOR"]})
print(json.dumps(r))
PY
}
export COMMIT DIRTY TN_SHA GOVERNOR

elapsed() { python3 -I -c 'import sys; print(f"{float(sys.argv[2]) - float(sys.argv[1]):.6f}")' "$1" "$2"; }

FAILED=0

run_tn() { # file device streams rep
  local file=$1 dev=$2 streams=$3 rep=$4
  local name; name=$(basename "$file")
  local tag; tag=$(printf '%s' "$name.$dev.s$streams" | tr -c 'A-Za-z0-9._-' '_')
  local tnc=$WORK/$tag.tnc
  [ "$KEEP" = 1 ] && tnc=$WORK/$tag.r$rep.tnc
  local base="tn|$TN_SHA|$name|$FILE_SHA|$dev|$streams|$rep"
  local sflags=""
  [ "$streams" != default ] && sflags="--streams $streams --min-stream-tokens 1"
  local t0 t1 before after rc st

  if ! done_ok "$base|compress" || [ ! -s "$tnc" ]; then
    wait_for_idle
    before=$(snapshot); st=$WORK/$tag.c.json; rm -f "$st"
    t0=$EPOCHREALTIME
    # shellcheck disable=SC2086
    "$TN" compress "$file" -o "$tnc" --device "$dev" $sflags $EXTRA --force --quiet --stats-json "$st" > "$WORK/$tag.c.log" 2>&1; rc=$?
    t1=$EPOCHREALTIME
    after=$(snapshot)
    if [ $rc -eq 0 ]; then
      record "$base|compress" tn "$file" "$dev" "$streams" "$rep" compress ok "$(elapsed "$t0" "$t1")" "$before" "$after" "$st" "{\"compressed_sha256\": \"$(sha256sum "$tnc" | cut -d' ' -f1)\"}"
    else
      record "$base|compress" tn "$file" "$dev" "$streams" "$rep" compress failed "$(elapsed "$t0" "$t1")" "$before" "$after" "" "{\"error\": $(tail -1 "$WORK/$tag.c.log" | python3 -I -c 'import json,sys; print(json.dumps(sys.stdin.read().strip()))')}"
      echo "  FAILED compress $name $dev streams=$streams: $(tail -1 "$WORK/$tag.c.log")" >&2; FAILED=$((FAILED+1)); return
    fi
  fi
  if ! done_ok "$base|decompress"; then
    wait_for_idle
    before=$(snapshot); st=$WORK/$tag.d.json; rm -f "$st"
    t0=$EPOCHREALTIME
    "$TN" decompress "$tnc" -o "$WORK/$tag.out" --device "$dev" --force --quiet --stats-json "$st" > "$WORK/$tag.d.log" 2>&1; rc=$?
    t1=$EPOCHREALTIME
    after=$(snapshot)
    local same=false; [ $rc -eq 0 ] && cmp -s "$WORK/$tag.out" "$file" && same=true
    rm -f "$WORK/$tag.out"
    if [ $rc -eq 0 ] && [ $same = true ]; then
      record "$base|decompress" tn "$file" "$dev" "$streams" "$rep" decompress ok "$(elapsed "$t0" "$t1")" "$before" "$after" "$st" '{"roundtrip_ok": true}'
    else
      record "$base|decompress" tn "$file" "$dev" "$streams" "$rep" decompress failed "$(elapsed "$t0" "$t1")" "$before" "$after" "$st" "{\"roundtrip_ok\": $same, \"error\": $(tail -1 "$WORK/$tag.d.log" | python3 -I -c 'import json,sys; print(json.dumps(sys.stdin.read().strip()))')}"
      echo "  FAILED decompress $name $dev streams=$streams (exit $rc, output equal: $same)" >&2; FAILED=$((FAILED+1)); return
    fi
  fi
  echo "  ok  $name  $dev  streams=$streams  rep=$rep"
}

# ---------------------------------------------------------------------------------------
# REFERENCE SYSTEMS (off by default; enable with --refs "general cuda nacrith tnpy")
#
# Each is run through run_ref: compress command, decompress command, both reading $IN and
# writing $OUTF, timed and verified like the tn runs, recorded with "system": <label>.
# `general` works as is. The three neural references are templates: check the interpreter
# (REF_PYTHON, usually a virtual environment), the folders and the flags against the paper's
# protocol before the official session; they were not run when this script was written.
# ---------------------------------------------------------------------------------------
REF_PYTHON=${REF_PYTHON:-python3}
REF_NACRITH_DIR=${REF_NACRITH_DIR:-}   # a checkout of Nacrith-GPU
REF_TNPY_DIR=${REF_TNPY_DIR:-}         # a checkout of the Python TurboNacrith

run_ref() { # label device file rep compress-command decompress-command   (commands use $IN and $OUTF)
  local label=$1 dev=$2 file=$3 rep=$4 ccmd=$5 dcmd=$6
  local name; name=$(basename "$file")
  local tag; tag=$(printf '%s' "ref.$label.$name" | tr -c 'A-Za-z0-9._-' '_')
  local base="$label|$name|$FILE_SHA|$dev|ref|$rep"
  local t0 t1 before after rc bytes orig
  orig=$(stat -c %s "$file")
  if ! done_ok "$base|compress" || [ ! -s "$WORK/$tag.cmp" ]; then
    wait_for_idle; before=$(snapshot); t0=$EPOCHREALTIME
    IN=$file OUTF=$WORK/$tag.cmp bash -c "$ccmd" > "$WORK/$tag.c.log" 2>&1; rc=$?
    t1=$EPOCHREALTIME; after=$(snapshot)
    if [ $rc -ne 0 ] || [ ! -s "$WORK/$tag.cmp" ]; then
      record "$base|compress" "$label" "$file" "$dev" ref "$rep" compress failed "$(elapsed "$t0" "$t1")" "$before" "$after" "" '{}'
      echo "  FAILED reference $label compress $name (see $WORK/$tag.c.log)" >&2; FAILED=$((FAILED+1)); return
    fi
    bytes=$(stat -c %s "$WORK/$tag.cmp")
    record "$base|compress" "$label" "$file" "$dev" ref "$rep" compress ok "$(elapsed "$t0" "$t1")" "$before" "$after" "" \
      "{\"original_bytes\": $orig, \"compressed_bytes\": $bytes, \"bpb\": $(python3 -I -c "print($bytes * 8 / max($orig, 1))"), \"command\": $(printf '%s' "$ccmd" | python3 -I -c 'import json,sys; print(json.dumps(sys.stdin.read()))')}"
  fi
  if ! done_ok "$base|decompress"; then
    wait_for_idle; before=$(snapshot); t0=$EPOCHREALTIME
    IN=$WORK/$tag.cmp OUTF=$WORK/$tag.out bash -c "$dcmd" > "$WORK/$tag.d.log" 2>&1; rc=$?
    t1=$EPOCHREALTIME; after=$(snapshot)
    local same=false; [ $rc -eq 0 ] && cmp -s "$WORK/$tag.out" "$file" && same=true
    rm -f "$WORK/$tag.out"
    record "$base|decompress" "$label" "$file" "$dev" ref "$rep" decompress "$([ $same = true ] && echo ok || echo failed)" "$(elapsed "$t0" "$t1")" "$before" "$after" "" "{\"original_bytes\": $orig, \"roundtrip_ok\": $same}"
    [ $same = true ] || { echo "  FAILED reference $label decompress $name" >&2; FAILED=$((FAILED+1)); return; }
  fi
  echo "  ok  $name  reference $label  rep=$rep"
}

refs_for_file() { # file rep
  local file=$1 rep=$2 ref
  for ref in $REFS; do
    case "$ref" in
      general)
        command -v gzip   >/dev/null && run_ref gzip-9      cpu "$file" "$rep" 'gzip -9 -c "$IN" > "$OUTF"'                    'gzip -dc "$IN" > "$OUTF"'
        command -v bzip2  >/dev/null && run_ref bzip2-9     cpu "$file" "$rep" 'bzip2 -9 -c "$IN" > "$OUTF"'                   'bzip2 -dc "$IN" > "$OUTF"'
        command -v xz     >/dev/null && run_ref xz-9e       cpu "$file" "$rep" 'xz -9e -T1 -c "$IN" > "$OUTF"'                 'xz -dc "$IN" > "$OUTF"'
        command -v zstd   >/dev/null && run_ref zstd-19     cpu "$file" "$rep" 'zstd -19 -T1 -q -c "$IN" > "$OUTF"'            'zstd -dq -c "$IN" > "$OUTF"'
        command -v zstd   >/dev/null && run_ref zstd-ultra22 cpu "$file" "$rep" 'zstd --ultra -22 --long=27 -T1 -q -c "$IN" > "$OUTF"' 'zstd -dq --long=27 -c "$IN" > "$OUTF"'
        command -v brotli >/dev/null && run_ref brotli-11   cpu "$file" "$rep" 'brotli -q 11 --lgwin=24 -c "$IN" > "$OUTF"'    'brotli -dc "$IN" > "$OUTF"'
        ;;
      cuda)    # the CUDA engine of basalt-smol behind the Nacrith-GPU pipeline (Python)
        run_ref nacrith-basalt-cuda cuda "$file" "$rep" \
          "cd '$REF_NACRITH_DIR' && $REF_PYTHON cli.py compress \"\$IN\" \"\$OUTF\" --backend basalt" \
          "cd '$REF_NACRITH_DIR' && $REF_PYTHON cli.py decompress \"\$IN\" \"\$OUTF\" --backend basalt"
        ;;
      nacrith) # Nacrith-GPU with its llama.cpp backend
        run_ref nacrith-llamacpp cuda "$file" "$rep" \
          "cd '$REF_NACRITH_DIR' && $REF_PYTHON cli.py compress \"\$IN\" \"\$OUTF\" --backend llama" \
          "cd '$REF_NACRITH_DIR' && $REF_PYTHON cli.py decompress \"\$IN\" \"\$OUTF\" --backend llama"
        ;;
      tnpy)    # the Python TurboNacrith (float CUDA engine, full ensemble)
        run_ref turbonacrith-python cuda "$file" "$rep" \
          "cd '$REF_TNPY_DIR' && $REF_PYTHON -m turbonacrith compress \"\$IN\" \"\$OUTF\" -q" \
          "cd '$REF_TNPY_DIR' && $REF_PYTHON -m turbonacrith decompress \"\$IN\" \"\$OUTF\" -q"
        ;;
      *) echo "bench_suite: unknown reference system '$ref' (general, cuda, nacrith, tnpy)" >&2 ;;
    esac
  done
}

# ---------------------------------------------------------------------------------------
# the session
# ---------------------------------------------------------------------------------------
python3 -I -c '
import json, os, sys, time
print(json.dumps({"kind": "session", "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "commit": sys.argv[1], "dirty": sys.argv[2] == "1",
  "tn_sha256": sys.argv[3], "governor": sys.argv[4], "cpu": sys.argv[5], "threads": int(sys.argv[6]), "gpu": sys.argv[7] or None,
  "kernel": " ".join(os.uname()[i] for i in (0, 2, 4)), "devices": sys.argv[8].split(), "streams": sys.argv[9].split(), "reps": int(sys.argv[10]),
  "refs": sys.argv[11].split(), "extra": sys.argv[12], "tn_devices": sys.argv[13].splitlines()}))' \
  "$COMMIT" "$DIRTY" "$TN_SHA" "$GOVERNOR" "$CPU_MODEL" "$THREADS" "$GPU_NAME" "$USE_DEVICES" "$STREAMS" "$REPS" "$REFS" "$EXTRA" "$DEVLIST" >> "$RESULTS"

load1=$(cut -d' ' -f1 /proc/loadavg)
python3 -I -c 'import sys; sys.exit(0 if float(sys.argv[1]) > 1.0 else 1)' "$load1" && echo "bench_suite: WARNING: load average is $load1; timings taken now are not official (use --max-load to wait for an idle machine)" >&2
[ "$GOVERNOR" = performance ] || echo "bench_suite: note: CPU governor is '$GOVERNOR' (recorded with every run)" >&2

# repetitions are the outer loop, so that a drift of the machine spreads over all configurations
for rep in $(seq 1 "$REPS"); do
  for file in $FILES; do
    FILE_SHA=$(sha256sum "$file" | cut -c1-16)
    for dev in $USE_DEVICES; do
      for streams in $STREAMS; do
        run_tn "$file" "$dev" "$streams" "$rep"
      done
    done
    refs_for_file "$file" "$rep"
  done
done

echo
summary
[ "$FAILED" -eq 0 ] || { echo "bench_suite: $FAILED run(s) failed" >&2; exit 1; }
