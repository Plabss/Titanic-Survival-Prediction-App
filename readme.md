# 🚢 Titanic Survival Prediction Dashboard

[![Streamlit App](https://img.shields.io/badge/Streamlit-Live_App-ff4b4b?logo=streamlit)](https://titanic-survival-prediction-app-v1.streamlit.app/)

This is an interactive web app built with Streamlit that predicts passenger survival on the RMS Titanic.

It uses a complete machine learning pipeline built with Scikit-learn, which is loaded into the app to make real-time predictions based on user input.

## ✨ Features

* **Interactive Prediction:** Enter a passenger's details (Class, Sex, Age, Fare, etc.) in the sidebar to get an instant survival prediction.
* **Probability Score:** See the exact probability of survival vs. non-survival for each prediction.
* **Data Visualization:** Explore interactive plots of the original training data to see survival trends by:
    * Passenger Class
    * Sex
    * Age Distribution
* **Model Explainability:** View feature importance plots to understand which factors (e.g., `Sex`, `Pclass`, `Fare`) most influenced the model's predictions.

## 🛠️ How It Works (Tech Stack)

This project uses a complete `scikit-learn` pipeline for all data processing and modeling:

1.  **Custom Transformers:** Custom classes (like `TitleExtractor`, `AgeBinner`, `FamilyFeatureGenerator`) handle all feature engineering steps.
2.  **`ColumnTransformer`:** A central preprocessor imputes missing data, scales numerical features, and encodes categorical features.
3.  **Ensemble Model:** A `VotingClassifier` combines the predictions from three models:
    * Random Forest
    * XGBoost
    * Logistic Regression
4.  **Streamlit UI:** The entire saved pipeline (`.pkl` file) is loaded into the Streamlit interface, allowing it to perform all preprocessing and prediction steps on raw user input.

## 🚀 How to Run Locally

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/Plabss/Titanic-Survival-Prediction-App
    cd Titanic-Survival-Prediction-App
    ```

    
2.  **Install the dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
    
3.  **Run the Streamlit app:**
    ```bash
    streamlit run app.py
    ```