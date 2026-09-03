import logging
import os
import sys
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import util
from flask import Flask, jsonify, render_template, request, send_from_directory

app = Flask(__name__, template_folder="templates")
util.load_saved_artifacts()
@app.route("/", methods=["GET", "POST"])
def index() -> Any:
    """
    API Endpoint: Renders the main HTML template for the web UI.
    Returns:
        Flask Response: The rendered index.html template.
    """
    return render_template("index.html")
@app.route("/assets/<path:filename>")
def assets(filename: str) -> Any:
    """
    API Endpoint: Serves static assets (CSS, JS, Images).
    Args:
        filename (str): The requested asset filename.
    Returns:
        Flask Response: The requested static file.
    """
    static_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
    return send_from_directory(static_dir, filename)
@app.route("/classify_image", methods=["POST"])
def classify_image() -> Any:
    """
    API Endpoint: Receives a base64 encoded image from the UI and returns
    the classification result.
    Returns:
        Flask Response: A JSON object containing the classification array.
    """
    _image_data = request.form["image_data"]
    
    import cv2
    try:
        cv2_info = {
            'version': getattr(cv2, '__version__', 'unknown'),
            'file': getattr(cv2, '__file__', 'unknown'),
            'dir': dir(cv2)
        }
    except Exception as e:
        logging.getLogger(__name__).debug("Server operation failed", exc_info=True)
        cv2_info = {'error': str(e)}
    response = jsonify({'cv2_info': cv2_info})

    response.headers.add("Access-Control-Allow-Origin", "*")
    return response
if __name__ == "__main__":
    print("Starting Python Flask Server for Sports Celebrity Face Recognition")
    app.run(port=5000)
