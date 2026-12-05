#!/usr/bin/env bash
# End-to-end test: runs the real miner binary against tests/mock_pools.py for
# every algorithm. Needs an OpenCL device (a CPU runtime such as PoCL works:
# the miner is started with --opencl-allow-cpu).
#   tests/e2e.sh [build/opalrig] [algo ...]
set -u
BIN=${1:-build/opalrig}
shift || true
ALGOS=${*:-hns ergo quantus pearl}
DIR=$(cd "$(dirname "$0")" && pwd)
PORT=${E2E_PORT:-34555}
fail=0

for algo in $ALGOS; do
  PORT=$((PORT + 1))
  case $algo in
    hns)     url="stratum+tcp://127.0.0.1:$PORT"; extra=() ;;
    ergo)    url="stratum+tcp://127.0.0.1:$PORT"; extra=(--algo-param ergo.n=16384) ;;
    quantus) url="stratum+tcp://127.0.0.1:$PORT"; extra=() ;;
    pearl)   url="pearl+tcp://127.0.0.1:$PORT";   extra=() ;;
  esac
  python3 "$DIR/mock_pools.py" "$algo" --port "$PORT" --shares 4 --timeout 150 &
  mock=$!
  sleep 0.5
  "$BIN" -a "$algo" -o "$url" -u e2e.worker -p x --opencl-allow-cpu --no-color --retry-pause 1 "${extra[@]}" \
    > "/tmp/opalrig-e2e-$algo.log" 2>&1 &
  miner=$!
  wait $mock
  rc=$?
  kill $miner 2>/dev/null
  wait $miner 2>/dev/null
  if [ $rc -eq 0 ]; then
    echo "PASS $algo  ($(grep -c 'accepted' "/tmp/opalrig-e2e-$algo.log") accepted lines in miner log)"
  else
    echo "FAIL $algo (mock exit $rc) - miner log: /tmp/opalrig-e2e-$algo.log"
    tail -n 15 "/tmp/opalrig-e2e-$algo.log"
    fail=1
  fi
done
exit $fail
