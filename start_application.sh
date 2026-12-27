#!/usr/bin/env bash
# Start the API (port 8000) and the dashboard (port 5173)

set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

# Python environment
export MPLCONFIGDIR="/tmp/mpl"
mkdir -p /tmp/mpl

if [ -d "venv" ]; then
    source venv/bin/activate
    echo "Using venv"
else
    echo "venv not found, using the global python3"
fi

echo "Starting the API on http://localhost:8000..."
python3 -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000 &
BACKEND_PID=$!

# Stop both servers on Ctrl+C
cleanup() {
    echo ""
    echo "Stopping..."
    kill $BACKEND_PID 2>/dev/null || true
    kill $FRONTEND_PID 2>/dev/null || true
    exit 0
}
trap cleanup SIGINT SIGTERM EXIT

sleep 2

echo "Starting the dashboard on http://localhost:5173..."
cd frontend
npm run dev -- --host 0.0.0.0 --port 5173 &
FRONTEND_PID=$!

echo ""
echo "Ready:"
echo "  Dashboard: http://localhost:5173"
echo "  API docs:  http://localhost:8000/docs"
echo "Press Ctrl+C to stop."

wait $FRONTEND_PID $BACKEND_PID

