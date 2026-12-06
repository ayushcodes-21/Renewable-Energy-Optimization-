"""
RenewableAI - Backend API Launcher
Starts the FastAPI backend on http://localhost:8000
Works regardless of which directory you run it from.
"""
import os
import sys
import uvicorn

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

if __name__ == "__main__":
    print("=" * 60)
    print(" RenewableAI - FastAPI Prediction Server")
    print("=" * 60)
    print(" Backend API URL : http://localhost:8000")
    print(" Interactive Docs: http://localhost:8000/docs")
    print(" Health Endpoint : http://localhost:8000/health")
    print(" Press Ctrl+C to stop the server.")
    print("=" * 60)
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True, app_dir=BASE_DIR)
