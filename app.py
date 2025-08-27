import numpy as np
import pandas as pd
from flask import Flask, request, render_template
import pickle

# initalize the flask app instance
app = Flask(__name__)

# load the pickle model
model = pickle.load(open('models/svc_model.pkl', 'rb'))

@app.route("/")
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    float_features = [float(x) for x in request.form.values()]
    features_name = [np.array(float_features)]
    #features_df = pd.DataFrame([float_features], columns=features_name)
    predction = model.predict(features_name)

    return render_template('index.html', prediction_text='The flower species is {}'.format(predction))

if __name__ == '__main__':
    app.run(debug=True)
