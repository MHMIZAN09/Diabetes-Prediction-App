import gradio as gr
import pandas as pd
import pickle

# Load the trained model
with open("diabetes_model.pkl", "rb") as f:
    model = pickle.load(f)


# Prediction function
def predict_diabetes(
    pregnancies,
    glucose,
    blood_pressure,
    skin_thickness,
    insulin,
    bmi,
    diabetes_pedigree_function,
    age,
):
    try:
        # Convert input into DataFrame for prediction
        input_data = pd.DataFrame(
            [
                {
                    "Pregnancies": pregnancies,
                    "Glucose": glucose,
                    "BloodPressure": blood_pressure,
                    "SkinThickness": skin_thickness,
                    "Insulin": insulin,
                    "BMI": bmi,
                    "DiabetesPedigreeFunction": diabetes_pedigree_function,
                    "Age": age,
                }
            ]
        )

        # Prediction
        prediction = model.predict(input_data)

        result = "Diabetic" if prediction[0] == 1 else "Non-Diabetic"

        return result

    except Exception as e:
        return f"Error: {str(e)}"


# Gradio Interface
interface = gr.Interface(
    fn=predict_diabetes,
    inputs=[
        gr.Number(label="Pregnancies", value=1),
        gr.Number(label="Glucose", value=120),
        gr.Number(label="Blood Pressure", value=70),
        gr.Number(label="Skin Thickness", value=20),
        gr.Number(label="Insulin", value=80),
        gr.Number(label="BMI", value=25.0),
        gr.Number(label="Diabetes Pedigree Function", value=0.5),
        gr.Number(label="Age", value=30),
    ],
    outputs=gr.Text(label="Prediction Result"),
    title="Diabetes Prediction App",
    description="Enter the health parameters to predict whether a person is diabetic or not.",
)

# Run app
if __name__ == "__main__":
    interface.launch()
