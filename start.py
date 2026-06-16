"""Launch Aadya Study Agent — run: python start.py"""
import subprocess, sys, os, webbrowser, threading, time
from pathlib import Path

PORT = 8090
os.chdir(Path(__file__).parent)

def open_browser():
    time.sleep(2)
    webbrowser.open(f"http://localhost:{PORT}")

threading.Thread(target=open_browser, daemon=True).start()
subprocess.run([sys.executable, "-m", "uvicorn", "backend.main:app",
                "--host", "0.0.0.0", "--port", str(PORT), "--reload"])
