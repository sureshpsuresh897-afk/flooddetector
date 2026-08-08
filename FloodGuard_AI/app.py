from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

MODEL_FILE = "floods.pkl"
TRANSFORM_FILE = "transform.pkl"


# -------------------------------
# LOAD MODEL
# -------------------------------

try:

    with open(MODEL_FILE, "rb") as f:
        model = pickle.load(f)

    print("KNN model loaded successfully.")

except Exception as e:

    print("Error loading flood.pkl:")
    print(e)

    model = None


# -------------------------------
# LOAD TRANSFORMER
# -------------------------------

try:

    with open(TRANSFORM_FILE, "rb") as f:
        transformer = pickle.load(f)

    print("Transformer loaded successfully.")

except Exception as e:

    print("Error loading transform.pkl:")
    print(e)

    transformer = None


# -------------------------------
# HOME
# -------------------------------

@app.route("/")
def home():

    return render_template("index.html")


# -------------------------------
# PREDICTION
# -------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    try:

        cloud_cover = float(
            request.form["cloud_cover"]
        )

        annual_rainfall = float(
            request.form["annual_rainfall"]
        )

        jan_feb = float(
            request.form["jan_feb"]
        )

        march_may = float(
            request.form["march_may"]
        )

        june_sep = float(
            request.form["june_sep"]
        )


        # IMPORTANT:
        # Feature order must match
        # your training dataset.

        input_data = np.array([[

            cloud_cover,
            annual_rainfall,
            jan_feb,
            march_may,
            june_sep

        ]])


        # Apply preprocessing

        transformed_data = transformer.transform(
            input_data
        )


        # KNN prediction

        prediction = model.predict(
            transformed_data
        )[0]


        print(
            "Prediction:",
            prediction
        )


        # Convert prediction to string

        prediction_string = str(
            prediction
        ).lower().strip()


        # Flood classification

        if prediction_string in [

            "1",
            "true",
            "yes",
            "y",
            "flood",
            "floods",
            "high"

        ]:

            result = "Flood Risk Detected"

            risk = "HIGH"


        else:

            result = "No Flood Risk Detected"

            risk = "LOW"


        # -------------------------------
        # CONFIDENCE
        # -------------------------------

        probability = None


        if hasattr(
            model,
            "predict_proba"
        ):

            try:

                probabilities = (
                    model.predict_proba(
                        transformed_data
                    )[0]
                )

                classes = model.classes_

                index = list(
                    classes
                ).index(
                    prediction
                )

                probability = (
                    probabilities[index]
                    * 100
                )

            except Exception:

                probability = None


        return render_template(

            "index.html",

            result=result,

            risk=risk,

            probability=probability,

            cloud_cover=cloud_cover,

            annual_rainfall=annual_rainfall,

            jan_feb=jan_feb,

            march_may=march_may,

            june_sep=june_sep

        )


    except Exception as e:

        print(
            "Prediction Error:",
            e
        )

        return render_template(

            "index.html",

            error=str(e)

        )


# -------------------------------
# HEALTH CHECK
# -------------------------------

@app.route("/health")
def health():

    return {

        "status": "online",

        "model": "KNN",

        "model_loaded":
            model is not None,

        "transformer_loaded":
            transformer is not None

    }


# -------------------------------
# RUN SERVER
# -------------------------------

if __name__ == "__main__":

    app.run(

        host="0.0.0.0",

        port=5000,

        debug=True

    )