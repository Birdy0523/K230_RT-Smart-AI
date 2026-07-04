"""
K230人脸识别系统 - Flask Web服务
提供 API 接口和 Web 管理页面
"""
from flask import Flask, request, jsonify, render_template, send_from_directory
from database import (
    init_db,
    add_attendance,
    get_recent_attendance,
    add_warning,
    get_warnings,
    get_stats,
    clear_all,
)
import os

app = Flask(__name__)
app.config["JSON_AS_ASCII"] = False

init_db()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/attendance", methods=["POST"])
def api_add_attendance():
    data = request.get_json(force=True)
    name = data.get("name", "Unknown")
    confidence = data.get("confidence", 0.0)
    timestamp = data.get("timestamp", None)
    record_id = add_attendance(name, confidence, timestamp)
    return jsonify({"id": record_id, "status": "ok"})


@app.route("/api/records", methods=["GET"])
def api_get_records():
    limit = request.args.get("limit", 50, type=int)
    records = get_recent_attendance(limit)
    return jsonify(records)


@app.route("/api/warning", methods=["POST"])
def api_add_warning():
    data = request.get_json(force=True)
    wtype = data.get("type", "unknown")
    detail = data.get("detail", "")
    severity = data.get("severity", "warning")
    timestamp = data.get("timestamp", None)
    record_id = add_warning(wtype, detail, severity, timestamp)
    return jsonify({"id": record_id, "status": "ok"})


@app.route("/api/warnings", methods=["GET"])
def api_get_warnings():
    limit = request.args.get("limit", 50, type=int)
    warnings = get_warnings(limit)
    return jsonify(warnings)


@app.route("/api/stats", methods=["GET"])
def api_get_stats():
    return jsonify(get_stats())


@app.route("/api/clear", methods=["POST"])
def api_clear():
    clear_all()
    return jsonify({"status": "ok", "message": "All records cleared"})


if __name__ == "__main__":
    print("=" * 50)
    print("  K230 Face Recognition - PC Management Console")
    print("  http://localhost:5000")
    print("=" * 50)
    app.run(host="0.0.0.0", port=5000, debug=True)
