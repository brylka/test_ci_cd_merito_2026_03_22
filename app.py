import numpy as np
from flask import Flask, render_template, request
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_digits

data = load_digits()
X, y = data.data, data.target

model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
model.fit(X, y)

app = Flask(__name__)

@app.route("/", methods=['GET', 'POST'])
def index():
    digit = None
    if request.method == 'POST':
        file = request.files['image']
        img = Image.open(file).convert('L')
        img = img.resize((8,8))
        data = np.array(img)
        data = 16 - data / 255 * 16
        data = data.flatten().reshape(1,-1)
        digit = model.predict(data)[0]
        print(digit)

    return render_template('index.html', digit=digit)

if __name__ == '__main__':
    app.run()