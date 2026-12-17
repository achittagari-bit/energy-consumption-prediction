from flask import Flask, jsonify, send_from_directory
from model import build_forecast
from datetime import datetime
import traceback
import threading

app = Flask(__name__, static_folder="static")
lock = threading.Lock()

@app.get("/")
def home():
    return send_from_directory(app.static_folder, "index.html")

@app.get("/api/forecast")
def forecast():
    try:
        with lock:
            result = build_forecast()
        result["generated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        return jsonify(result)
    except Exception as exc:
        traceback.print_exc()
        return jsonify({"error": str(exc)}), 500

@app.get("/health")
def health():
    return jsonify({"status": "ok"})

if __name__ == "__main__":
    print("VoltIQ running at http://127.0.0.1:8000")
    print("Forecast API: http://127.0.0.1:8000/api/forecast")
    app.run(host="127.0.0.1", port=8000, debug=False)
