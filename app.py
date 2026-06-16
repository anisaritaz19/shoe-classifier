import os
import uuid
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
from werkzeug.utils import secure_filename
from utils.predict import predict_image

app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'shoe-classifier-secret-key-2024')

UPLOAD_FOLDER = os.path.join('static', 'uploads')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp', 'bmp'}
MAX_CONTENT_LENGTH = 10 * 1024 * 1024  # 10 MB

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


def allowed_file(filename: str) -> bool:
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/')
def home():
    return render_template('home.html')


@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('Tidak ada file yang dipilih.', 'danger')
            return redirect(request.url)

        file = request.files['file']

        if file.filename == '':
            flash('Tidak ada file yang dipilih.', 'danger')
            return redirect(request.url)

        if not allowed_file(file.filename):
            flash('Format file tidak didukung. Gunakan PNG, JPG, JPEG, WEBP, atau BMP.', 'warning')
            return redirect(request.url)

        try:
            ext = file.filename.rsplit('.', 1)[1].lower()
            unique_name = f"{uuid.uuid4().hex}.{ext}"
            filename = secure_filename(unique_name)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            result = predict_image(filepath)

            image_url = url_for('static', filename=f'uploads/{filename}')

            return render_template(
                'result.html',
                image_url=image_url,
                class_name=result['class_name'],
                confidence=result['confidence'],
                all_scores=result['all_scores'],
                filename=filename,
            )

        except FileNotFoundError as e:
            flash(str(e), 'danger')
            return redirect(request.url)
        except Exception as e:
            flash(f'Terjadi kesalahan saat memproses gambar: {str(e)}', 'danger')
            return redirect(request.url)

    return render_template('predict.html')


@app.errorhandler(413)
def too_large(e):
    flash('Ukuran file terlalu besar. Maksimal 10 MB.', 'danger')
    return redirect(url_for('predict'))


@app.errorhandler(404)
def not_found(e):
    return render_template('404.html'), 404


@app.errorhandler(500)
def server_error(e):
    return render_template('500.html'), 500


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('FLASK_ENV', 'production') == 'development'
    app.run(host='0.0.0.0', port=port, debug=debug)
