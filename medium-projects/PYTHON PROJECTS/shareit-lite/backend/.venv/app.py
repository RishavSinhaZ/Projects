# backend/app.py
import os
import socket
from flask import Flask, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename

BASE_DIR = os.path.join(os.path.dirname(__file__), "backend")
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
STATIC_FOLDER = os.path.join(BASE_DIR, "static")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(STATIC_FOLDER, exist_ok=True)

app = Flask(__name__, static_folder=STATIC_FOLDER, static_url_path='/static')
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 5 * 1024 * 1024 * 1024  # 5GB cap (adjust as needed)

def get_local_ip():
    """Robust-ish method to get local LAN IP. If it fails, fallback to 127.0.0.1."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        # This doesn't need to actually reach the destination.
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
    except Exception:
        ip = "127.0.0.1"
    finally:
        s.close()
    return ip

@app.route('/')
def index():
    # Serve the static test UI if present
    return app.send_static_file('index.html')

@app.route('/upload', methods=['POST'])
def upload():
    if 'file' not in request.files:
        return jsonify(error='No file part'), 400
    f = request.files['file']
    if f.filename == '':
        return jsonify(error='No selected file'), 400
    filename = secure_filename(f.filename)
    save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    f.save(save_path)
    return jsonify(success=True, filename=filename), 200

@app.route('/files', methods=['GET'])
def list_files():
    files = os.listdir(app.config['UPLOAD_FOLDER'])
    return jsonify(files=files)

@app.route('/download/<path:filename>', methods=['GET'])
def download(filename):
    # will send with as_attachment so browser downloads it
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename, as_attachment=True)

if __name__ == '__main__':
    ip = get_local_ip()
    port = 5000
    print(f'>>> ShareIt-Lite backend running. Visit http://{ip}:{port} on another device on the SAME Wi-Fi.')
    # try to create a QR image you can scan from your phone (saved into static/qr.png)
    try:
        import qrcode
        qr_path = os.path.join(STATIC_FOLDER, 'qr.png')
        img = qrcode.make(f'http://{ip}:{port}')
        img.save(qr_path)
        print(f'QR image saved to {qr_path}')
    except Exception as e:
        print('QR generation skipped (qrcode not available):', e)
    # listen on all interfaces so other devices on LAN can connect
    app.run(host='0.0.0.0', port=port)
