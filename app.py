# Import Libraries
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os


from sklearn.base import BaseEstimator, TransformerMixin

# Custom Transformers
class TitleExtractor(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None): return self
    def transform(self, X):
        name_series = X.iloc[:, 0]
        title = name_series.str.extract(' ([A-Za-z]+)\\.', expand=False)
        title_mapping = {
            'Mlle': 'Miss', 'Ms': 'Miss', 'Mme': 'Mrs',
            'Lady': 'Rare', 'Countess': 'Rare', 'Capt': 'Rare', 'Col': 'Rare',
            'Don': 'Rare', 'Dr': 'Rare', 'Major': 'Rare', 'Rev': 'Rare',
            'Sir': 'Rare', 'Jonkheer': 'Rare', 'Dona': 'Rare'
        }
        transformed_title = title.map(
            lambda x: title_mapping.get(x, x)
        ).fillna('Unknown')
        return transformed_title.to_numpy().reshape(-1, 1)
    def get_feature_names_out(self, input_features=None): return ['Title']

class FamilyFeatureGenerator(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None): return self
    def transform(self, X):
        df = X.copy()
        family_size = df['SibSp'] + df['Parch'] + 1
        is_alone = (family_size == 1).astype(int)
        return np.c_[family_size, is_alone]
    def get_feature_names_out(self, input_features=None): return ['FamilySize', 'IsAlone']

class AgeBinner(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None): return self
    def transform(self, X):
        age_series = pd.Series(X.flatten())
        age_bins = [0, 12, 18, 35, 60, 100]
        age_labels = ['Child', 'Teen', 'Adult', 'Middle', 'Senior']
        age_group = pd.cut(age_series, bins=age_bins, labels=age_labels, right=True)
        return age_group.cat.add_categories('Unknown').fillna('Unknown').to_numpy().reshape(-1, 1)
    def get_feature_names_out(self, input_features=None): return ['AgeGroup']

class FareBinner(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None): return self
    def transform(self, X):
        fare_series = pd.Series(X.flatten())
        fare_bins = [0, 30, 75, 200, 1000] 
        fare_labels = ['Low', 'Medium', 'High', 'VeryHigh']
        fare_band = pd.cut(fare_series, bins=fare_bins, labels=fare_labels, include_lowest=True)
        return fare_band.cat.add_categories('Unknown').fillna('Unknown').to_numpy().reshape(-1, 1)
    def get_feature_names_out(self, input_features=None): return ['FareBand']


# Load Pipeline and Data
APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(APP_DIR, "models", "titanic_full_pipeline.pkl")
DATA_PATH = os.path.join(APP_DIR, "data", "train.csv")

@st.cache_resource
def load_pipeline():
    try:
        return joblib.load(MODEL_PATH)
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

@st.cache_data
def load_training_data():
    try:
        return pd.read_csv(DATA_PATH)
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

pipeline = load_pipeline()
raw_data = load_training_data()

if pipeline is None or raw_data is None:
    st.stop()

# App Title and Description
st.title("🚢 Titanic Survival Prediction")
st.markdown("""
This app uses a machine learning pipeline to predict whether a passenger 
would have survived the Titanic disaster.
""")


# Sidebar for User Input
st.sidebar.header("Enter Passenger Information")

name = st.sidebar.text_input("Name", "Mr. John Doe") 
pclass = st.sidebar.selectbox("Passenger Class (Pclass)", [1, 2, 3])
sex = st.sidebar.selectbox("Sex", ["male", "female"])
age = st.sidebar.slider("Age", 0, 100, 30)
sibsp = st.sidebar.slider("Siblings/Spouses Aboard (SibSp)", 0, 10, 0)
parch = st.sidebar.slider("Parents/Children Aboard (Parch)", 0, 10, 0)
fare = st.sidebar.number_input("Fare (in $)", 0.0, 1000.0, 50.0)
embarked = st.sidebar.selectbox("Port of Embarkation (Embarked)", ["S", "C", "Q"])


# Prediction Logic
if st.sidebar.button("Predict Survival"):
    
    input_data = pd.DataFrame({
        'PassengerId': [0], 'Pclass': [pclass], 'Name': [name],
        'Sex': [sex], 'Age': [age], 'SibSp': [sibsp], 'Parch': [parch],
        'Ticket': ['TICKET'], 'Fare': [fare], 'Cabin': [np.nan],
        'Embarked': [embarked]
    })
    
    try:
        # --- Prediction ---
        prediction = pipeline.predict(input_data)[0]
        probability = pipeline.predict_proba(input_data)[0]
        
        st.subheader("Prediction Result")
        if prediction == 1:
            st.success("✅ **Predicted to SURVIVE**")
            st.metric("Survival Probability", f"{probability[1]:.2%}")
        else:
            st.error("❌ **Predicted to NOT SURVIVE**")
            st.metric("Non-Survival Probability", f"{probability[0]:.2%}")
            
    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")


# Dataset Overview and Visualizations
st.header("Titanic Dataset Overview")
st.markdown("A look at the original training data used to build the model.")
if st.checkbox("Show raw training data"):
    st.dataframe(raw_data.head())

st.header("Visual Insights")
st.markdown("Exploring survival trends from the training data.")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Plot 1: Survival Rate by Passenger Class
sns.barplot(
    x='Pclass', 
    y='Survived', 
    data=raw_data, 
    ax=ax1, 
    palette='viridis',
    hue='Pclass',
    legend=False
)
ax1.set_title('Survival Rate by Passenger Class')
ax1.set_ylabel('Survival Rate')

# Plot 2: Survival Rate by Sex
sns.barplot(
    x='Sex', 
    y='Survived', 
    data=raw_data, 
    ax=ax2, 
    palette='rocket',
    hue='Sex',
    legend=False
)
ax2.set_title('Survival Rate by Sex')
ax2.set_ylabel('Survival Rate')

st.pyplot(fig)

# Plot 3: Age Distribution
fig2, ax3 = plt.subplots(figsize=(8, 5))
sns.histplot(raw_data['Age'].dropna(), bins=30, kde=True, ax=ax3, color='blue')
ax3.set_title('Age Distribution of Passengers')
ax3.set_xlabel('Age')
st.pyplot(fig2)


# Model Feature Importance
st.header("Model Feature Importance")
st.markdown("""
These plots show which features the models used most when making predictions.
(Based on the models *inside* our pipeline).
""")

if st.checkbox("Show Feature Importance Plots"):
    with st.spinner("Generating feature importance plots..."):
        
        # Get the preprocessor and feature names
        preprocessor = pipeline.named_steps['preprocessor']
        feature_names = preprocessor.get_feature_names_out()
        
        # Get the fitted models from the ensemble
        rf_model = pipeline.named_steps['model'].named_estimators_['rf']
        xgb_model = pipeline.named_steps['model'].named_estimators_['xgb']

        # Plot Random Forest Importances
        rf_importances = pd.Series(rf_model.feature_importances_, index=feature_names).sort_values(ascending=False)
        
        fig_rf, ax_rf = plt.subplots(figsize=(10, 6))
        sns.barplot(x=rf_importances.values, y=rf_importances.index, palette='viridis', hue=rf_importances.index, legend=False, ax=ax_rf)
        ax_rf.set_title('Random Forest Feature Importances')
        ax_rf.set_xlabel('Importance')
        ax_rf.set_ylabel('Feature')
        st.pyplot(fig_rf)

        # Plot XGBoost Importances 
        xgb_importances = pd.Series(xgb_model.feature_importances_, index=feature_names).sort_values(ascending=False)
        
        fig_xgb, ax_xgb = plt.subplots(figsize=(10, 6))
        sns.barplot(x=xgb_importances.values, y=xgb_importances.index, palette='rocket', hue=xgb_importances.index, legend=False, ax=ax_xgb)
        ax_xgb.set_title('XGBoost Feature Importances')
        ax_xgb.set_xlabel('Importance')
        ax_xgb.set_ylabel('Feature')
        st.pyplot(fig_xgb)