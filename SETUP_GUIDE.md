# Project Setup & Quickstart Guide

## Fake Review Detection Using Machine Learning and Network Analysis
**Developed by Rishi Maheshwari • Department of Computer Science & Engineering**

---

### Prerequisites
- **Python**: 3.13 or 3.14, except 3.14.1 (a NetworkX restriction)
- **Node.js**: v18.0.0 or higher
- **npm**: v9.0.0 or higher
- **Memory**: Minimum 4 GB RAM
- **OS**: macOS, Linux, or Windows (WSL2 recommended on Windows)

---

### Fast Setup (One Command)

On macOS and Linux:

```bash
# 1. Clone or extract the project archive
cd "MAJOR PROJECT FINAL"

# 2. Setup Python environment and install dependencies
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 3. Setup Frontend dependencies
cd frontend && npm install && cd ..

# 4. Start Full-Stack System
chmod +x start_application.sh
./start_application.sh
```

This launches:
- **Web Dashboard**: `http://localhost:5173`
- **FastAPI Backend & Interactive Swagger Docs**: `http://localhost:8000/docs`

---

### Manual Startup (Two Terminals)

#### Terminal 1 — FastAPI Backend (Port 8000)
```bash
# Activate virtual environment
source venv/bin/activate

# Start Uvicorn ASGI server
python3 -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

#### Terminal 2 — React / Vite Frontend (Port 5173)
```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser.

---

### Docker (API only)

This runs the FastAPI backend without installing Python. The image includes the data, the models and the TabICLv2 weights.

```bash
docker compose up --build
```

The API runs at `http://localhost:8000`. Start the dashboard separately with `cd frontend && npm install && npm run dev`.

---

### Running Automated Test Suites

- **Backend Pytest Suite** (37 tests):
  ```bash
  pytest
  ```

- **Frontend Vitest Suite** (17 tests):
  ```bash
  cd frontend
  npm test -- --run
  ```

- **Frontend Production Build**:
  ```bash
  cd frontend
  npm run build
  ```

