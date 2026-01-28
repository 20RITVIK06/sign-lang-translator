# Sign Language Translation System

End-to-end sign language translation using MediaPipe + PyTorch (NO vision LLMs).

## Quick Start

### Backend
```bash
cd backend
python -m venv venv
venv\Scripts\activate  # Windows
pip install -r requirements.txt
python -m api.server
```

### Frontend
```bash
cd frontend
npm install
npm start
```

Open `http://localhost:3000`

## Test
```bash
cd backend
python examples/test_camera.py
python examples/test_extraction.py
python examples/test_pipeline.py
```

## Architecture
Camera → MediaPipe → Normalizer → Sequences → Transformer → Grammar → WebSocket → React UI

All 8 phases implemented ✅
