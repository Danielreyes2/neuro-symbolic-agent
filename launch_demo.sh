#!/usr/bin/env bash
# One-click offline stage launcher for VeriSolve-RL class presentation.
# Starts Unified App (:7860), Poker Table (:7865), and Blackjack Casino (:7866),
# waits until all 3 respond healthy, and opens the keynote dashboard.

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

CHECK_ONLY=0
if [[ "${1:-}" == "--check" ]]; then
  CHECK_ONLY=1
fi

PIDS=()
cleanup() {
  if [[ ${#PIDS[@]} -gt 0 ]]; then
    echo ""
    echo "Shutting down VeriSolve-RL demo servers..."
    for pid in "${PIDS[@]}"; do
      kill "$pid" 2>/dev/null || true
    done
  fi
}
trap cleanup EXIT INT TERM

wait_port() {
  local port="$1"
  local name="$2"
  for _ in $(seq 1 40); do
    if curl -fsS "http://127.0.0.1:${port}/" >/dev/null 2>&1; then
      echo "  [OK] ${name} ready at http://127.0.0.1:${port}"
      return 0
    fi
    sleep 0.5
  done
  echo "  [ERR] ${name} did not respond on port ${port}"
  return 1
}

echo "Starting VeriSolve-RL Demo Suite (100% offline-capable)..."

if ! curl -fsS "http://127.0.0.1:7860/" >/dev/null 2>&1; then
  uv run --offline --with gradio --with ortools --with z3-solver --with treys --with certifi python3 app.py >/tmp/verisolve_app.log 2>&1 &
  PIDS+=($!)
fi

if ! curl -fsS "http://127.0.0.1:7865/" >/dev/null 2>&1; then
  uv run --offline --with ortools --with treys python3 poker/web_table_server.py --port 7865 --opponent verisolve >/tmp/verisolve_poker.log 2>&1 &
  PIDS+=($!)
fi

if ! curl -fsS "http://127.0.0.1:7866/" >/dev/null 2>&1; then
  uv run --offline --with ortools --with treys python3 blackjack/web_blackjack_server.py --port 7866 >/tmp/verisolve_bj.log 2>&1 &
  PIDS+=($!)
fi

wait_port 7860 "Unified 3-Tab App (Scheduler / Poker / Blackjack)"
wait_port 7865 "Full-Screen Poker Table"
wait_port 7866 "Full-Screen Blackjack Casino"

echo ""
echo "================================================================"
echo "  VeriSolve-RL Stage Suite READY!"
echo "  1. Keynote Slides (PPTX): VeriSolve_RL_Presentation.pptx"
echo "  2. Interactive HTML Deck: file://${ROOT}/demo_presentation.html"
echo "  3. Live Demo #1 (App)   : http://127.0.0.1:7860"
echo "  4. Full-Screen Poker    : http://127.0.0.1:7865"
echo "  5. Full-Screen Blackjack: http://127.0.0.1:7866"
echo "================================================================"

if [[ "$CHECK_ONLY" -eq 1 ]]; then
  echo "Health check passed!"
  exit 0
fi

if command -v open >/dev/null 2>&1; then
  open "http://127.0.0.1:7860" || true
  open "http://127.0.0.1:7866" || true
  open "${ROOT}/demo_presentation.html" || true
fi

if [[ ${#PIDS[@]} -gt 0 ]]; then
  echo "Press Ctrl+C to stop all servers."
  wait
fi
