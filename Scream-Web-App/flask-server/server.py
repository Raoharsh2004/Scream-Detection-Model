from flask import Flask, request, render_template
from flask_cors import CORS
from werkzeug.utils import secure_filename

import os
import pickle
import numpy as np
import pandas as pd
import librosa

from scipy.io.wavfile import read

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/members", methods=["POST"])
def members():

    try:

        if "file" not in request.files:
            return {"error": "No file uploaded"}, 400

        file = request.files["file"]

        if file.filename == "":
            return {"error": "No file selected"}, 400

        filename = secure_filename(file.filename)

        file_path = os.path.join(
            UPLOAD_FOLDER,
            filename
        )

        file.save(file_path)

        print("File uploaded:", file_path)

        # Load dataset
        df = pd.read_csv(
            "AI-stuff/newresources.csv",
            index_col=0
        )

        with open(
            "AI-stuff/begining index of testing files.txt",
            "r"
        ) as f:
            data1 = int(f.read())

        with open(
            "AI-stuff/input dimension for model.txt",
            "r"
        ) as f:
            data2 = int(f.read())

        X = df.iloc[:data1, 1:]
        y = df.iloc[:data1, 0]

        X2 = df.iloc[data1:, 1:]

        model = Sequential()

        model.add(
            Dense(
                12,
                input_dim=data2,
                activation="relu"
            )
        )

        model.add(Dense(8, activation="relu"))
        model.add(Dense(10, activation="relu"))
        model.add(Dense(5, activation="relu"))
        model.add(Dense(3, activation="relu"))
        model.add(Dense(1, activation="sigmoid"))

        model.compile(
            loss="binary_crossentropy",
            optimizer="adam",
            metrics=["accuracy"]
        )

        print("Training model...")

        model.fit(
            X,
            y,
            validation_split=0.33,
            epochs=5,
            batch_size=50,
            verbose=1
        )

        model.save("scream_model.keras")

        output1 = svm_process(file_path)

        output2 = process_file(
            file_path
        )

        if output1 and output2:

            return {
                "is_scream": "High",
                "number_color": 2
            }

        elif output1 or output2:

            return {
                "is_scream": "Medium",
                "number_color": 1
            }

        return {
            "is_scream": "Safe",
            "number_color": 0
        }

    except Exception as e:

        import traceback
        traceback.print_exc()

        return {
            "error": str(e)
        }, 500


def testing_unit(filename):

    test, sr = librosa.load(
        filename,
        sr=None
    )

    mfccs = np.mean(
        librosa.feature.mfcc(
            y=test,
            sr=sr,
            n_mfcc=40
        ).T,
        axis=0
    )

    return np.array([mfccs])


def process_file(filename):

    model = tf.keras.models.load_model(
        "scream_model.keras"
    )

    data, rs = read(filename)

    with open(
        "AI-stuff/input dimension for model.txt",
        "r"
    ) as f:
        suitable_length = int(
            f.read()
        )

    rs = rs.astype(float)

    rs = rs[: suitable_length + 1]

    arr = [pd.Series(rs.flatten())]

    df = pd.DataFrame(arr)

    X2 = df.iloc[:, :48250]

    prediction = model.predict(X2)

    return round(prediction[0][0]) == 1


def svm_process(filename):

    model1 = pickle.load(
        open(
            "AI-stuff/phase1_model.sav",
            "rb"
        )
    )

    model2 = pickle.load(
        open(
            "AI-stuff/phase2_model.sav",
            "rb"
        )
    )

    features = testing_unit(
        filename
    )

    result = model1.predict(
        features
    )

    if result[0] == 2:

        result2 = model2.predict(
            features
        )

        return result2[0] == 1

    return False


if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5050,
        debug=True
    )
