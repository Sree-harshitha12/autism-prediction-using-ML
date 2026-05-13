from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load the trained model
model = joblib.load('voting_clf.pkl')

@app.route('/')
def file():
    return render_template('tri.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        if request.method == 'POST':

            # Get form data
            A1 = float(request.form['A1'])
            print("1")
            A2 = float(request.form['A2'])
            print("2")
            A3 = float(request.form['A3'])
            print("3")
            A4 = float(request.form['A4'])
            print("4")
            A5 = float(request.form['A5'])
            print("5")
            A6 = float(request.form['A6'])
            print("6")
            A7 = float(request.form['A7'])
            print("7")
            A8 = float(request.form['A8'])
            print("8")
            A9 = float(request.form['A9'])
            print("9")
            A10 = float(request.form['A10'])
            print("10")
            Age_Months = float(request.form['Age_Months'])
            print("11")
            Qchat_10_Score = float(request.form['Qchat_10_Score'])
            print("12")
            Gender = float(request.form['Gender'])
            print("13")
            Ethnicity = float(request.form['Ethnicity'])
            print("14")
            Jaundice = float(request.form['Jaundice'])
            print("15")
            Family_member_with_ASD = float(request.form['Family_member_with_ASD'])
            print("16")
            Who_completed_the_test = float(request.form['Who_completed_the_test'])
            print("17")
            
            print(A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, Age_Months, Qchat_10_Score, Gender, Ethnicity,
                                 Jaundice, Family_member_with_ASD, Who_completed_the_test)
            
            # Prepare input data
            values = np.array([[A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, Age_Months, Qchat_10_Score, Gender, Ethnicity,
                                 Jaundice, Family_member_with_ASD, Who_completed_the_test]])

            prediction = model.predict(values)

            # Render the result template with the prediction
            return render_template('output.html', prediction=prediction)
    except Exception as e:
        # If any error occurs, render an error template
        return render_template('tri.html', error=str(e))

if __name__ == "_main_":
    app.run(debug=True)
