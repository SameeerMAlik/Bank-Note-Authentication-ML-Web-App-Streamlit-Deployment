# to run this paste streamlit run app.py in terminal
# =====================================================
# Bank Note Authentication using Streamlit
# =====================================================

# Import Streamlit for creating the web application
import streamlit as st

# Import Pickle to load the saved machine learning model
import pickle


# =====================================================
# Load the Trained Machine Learning Model
# =====================================================

# Open the pickle file in Read Binary mode
with open("ClassifierModel.pkl", "rb") as file:
    model = pickle.load(file)


# =====================================================
# Prediction Function
# =====================================================

def predict_note_authentication(variance, skewness, curtosis, entropy):
    """
    Takes the four input features from the user
    and returns the prediction from the ML model.
    """

    # Store all features in a 2D list because
    # scikit-learn expects input in the form:
    # [[feature1, feature2, feature3, feature4]]
    prediction = model.predict(
        [[variance, skewness, curtosis, entropy]]
    )

    # prediction is returned as an array
    # Example: array([1])

    # Return only the first value
    return prediction[0]


# =====================================================
# Main Function
# =====================================================

def main():

    # Main title
    st.title("🏦 Bank Note Authentication System")

    # Small description
    st.write(
        "Enter the bank note details below "
        "to check whether the note is Authentic or Fake."
    )

    st.markdown("---")

    # =================================================
    # User Inputs
    # =================================================

    # Number Input returns float values directly

    variance = st.number_input(
        "Variance",
        value=0.0
    )

    skewness = st.number_input(
        "Skewness",
        value=0.0
    )

    curtosis = st.number_input(
        "Curtosis",
        value=0.0
    )

    entropy = st.number_input(
        "Entropy",
        value=0.0
    )

    st.markdown("---")

    # =================================================
    # Prediction Button
    # =================================================

    if st.button("Predict"):

        # Call prediction function
        result = predict_note_authentication(
            variance,
            skewness,
            curtosis,
            entropy
        )

        # Display Result
        if result == 1:
            st.success("✅ Authentic Bank Note")

        else:
            st.error("❌ Fake Bank Note")

    # =================================================
    # About Button
    # =================================================

    if st.button("About"):

        st.info(
            """
            This application predicts whether a bank note
            is Authentic or Fake using a trained
            Machine Learning model.

            Developed using:
            • Python
            • Scikit-Learn
            • Streamlit
            """
        )


# =====================================================
# Run the Application
# =====================================================
if __name__ == "__main__":
    main()




    