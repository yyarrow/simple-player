"""Flask backend for gitar-partener.

Serves index.html and a single analysis endpoint. Keep tiny — the heavy
lifting is in analysis.py so it can be tested independently.
"""

from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

from analysis import analyze

ROOT = Path(__file__).parent
app = Flask(__name__, static_folder=None)


@app.route("/")
def index():
    return send_from_directory(ROOT, "index.html")


@app.route("/analyze", methods=["POST"])
def analyze_endpoint():
    wav = request.files.get("audio")
    score = request.files.get("score")
    if wav is None or score is None:
        return jsonify({"error": "Need both 'audio' and 'score' form fields."}), 400
    try:
        result = analyze(wav.read(), score.read().decode("utf-8"))
        return jsonify(result)
    except Exception as e:  # surface the error to the browser for MVP debugging
        app.logger.exception("analysis failed")
        return jsonify({"error": f"{type(e).__name__}: {e}"}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8124, debug=True)
