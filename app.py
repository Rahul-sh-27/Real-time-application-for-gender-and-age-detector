from flask import Flask, render_template, request, send_from_directory, jsonify
import os
from datetime import datetime, time
from werkzeug.utils import secure_filename

from utils import task1, task2, task3, task4, task5, task6

UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__, static_url_path='/static')
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/task1', methods=['GET','POST'])
def task1_page():
    result, img_path = None, None
    if request.method == 'POST' and 'image' in request.files:
        f = request.files['image']
        if f and f.filename:
            filename = secure_filename(f.filename)
            path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            f.save(path)
            result = task1.analyze(path)
            img_path = path
    return render_template('task1.html', result=result, img_path=img_path)

@app.route('/task2', methods=['GET','POST'])
def task2_page():
    result, img_path = None, None
    if request.method == 'POST' and 'image' in request.files:
        f = request.files['image']
        if f and f.filename:
            filename = secure_filename(f.filename)
            path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            f.save(path)
            result = task2.analyze(path)
            img_path = path
    return render_template('task2.html', result=result, img_path=img_path)

@app.route('/task3', methods=['GET','POST'])
def task3_page():
    result = None
    if request.method == 'POST' and 'audio' in request.files:
        f = request.files['audio']
        if f and f.filename:
            filename = secure_filename(f.filename)
            path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            f.save(path)
            result = task3.analyze(path)
    return render_template('task3.html', result=result)

@app.route('/task4', methods=['GET','POST'])
def task4_page():
    result, img_path, message = None, None, None
    now = datetime.now().time()
    allowed = time(18,0) <= now < time(22,0)
    if request.method == 'POST' and 'image' in request.files:
        if not allowed:
            message = "Operational only between 6 PM and 10 PM."
        else:
            f = request.files['image']
            if f and f.filename:
                filename = secure_filename(f.filename)
                path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                f.save(path)
                result = task4.predict_from_image(path)
                img_path = path
    return render_template('task4.html', result=result, img_path=img_path, message=message, allowed=allowed)

@app.route('/task4/stream_predict', methods=['POST'])
def task4_stream_predict():
    data = request.get_json(force=True)
    res = task4.predict_from_base64(data.get('imageData',''))
    return jsonify({"prediction": res})

@app.route('/task5', methods=['GET','POST'])
def task5_page():
    result, img_path = None, None
    if request.method == 'POST' and 'image' in request.files:
        f = request.files['image']
        if f and f.filename:
            filename = secure_filename(f.filename)
            path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            f.save(path)
            annotated, result = task5.process_image(path, app.config['UPLOAD_FOLDER'])
            img_path = annotated or path
    return render_template('task5.html', result=result, img_path=img_path)

@app.route('/task6', methods=['GET','POST'])
def task6_page():
    result, img_path = None, None
    if request.method == 'POST' and 'image' in request.files:
        f = request.files['image']
        if f and f.filename:
            filename = secure_filename(f.filename)
            path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            f.save(path)
            result = task6.analyze(path)
            img_path = path
    return render_template('task6.html', result=result, img_path=img_path)

@app.route('/uploads/<path:fn>')
def serve_upload(fn):
    return send_from_directory(app.config['UPLOAD_FOLDER'], fn)

if __name__ == '__main__':
    app.run(debug=True)
