#!/bin/bash
# Headless demo: (1) upstream unit tests (scripts/0_tests.py) with MOSEK calls routed to
# the open solver, (2) docker/demo.py (LIW example_result re-solve + small simulation).
set -o pipefail
cd /ws/certifiable_uda_loc
export OSRR_OPEN_SDP=1
rc_tests=0
if [ "${SKIP_TESTS:-0}" != "1" ]; then
  echo "===== [tests] scripts/0_tests.py ====="
  (cd /tmp && python /ws/certifiable_uda_loc/scripts/0_tests.py) 2>&1 | grep -v "^\s*$" | tail -n 60
  rc_tests=$?
  echo "[tests] exit code: $rc_tests"
fi
python docker/demo.py
rc=$?
if [ $rc_tests -ne 0 ] && [ $rc -eq 0 ]; then echo "[demo] NOTE: unit tests failed (rc=$rc_tests)"; fi
exit $rc
