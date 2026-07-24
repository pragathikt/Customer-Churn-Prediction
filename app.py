


import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score


# PAGE CONFIG

st.set_page_config(
    page_title='Bank Customer Churn Prediction Dashboard',
    page_icon='🏦',
    layout='wide'
)

# LOAD DATA AND PREPROCESS

df = pd.read_csv(r"C:\Users\Pragathi K T\Downloads\Bank Customer Churn Prediction.csv")

# Drop customer_id as done in the notebook
df.drop(['customer_id'], axis=1, inplace=True, errors='ignore')

# Label Encode categorical features as done in the notebook
le_country = LabelEncoder()
df['country'] = le_country.fit_transform(df['country'])

le_gender = LabelEncoder()
df['gender'] = le_gender.fit_transform(df['gender'])

# TRAIN MODEL

X = df.drop('churn', axis=1)
y = df['churn']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Using RandomForestClassifier as it showed good accuracy in the notebook
model = RandomForestClassifier(random_state=42)
model.fit(X_train_scaled, y_train)

# Calculate accuracy for display on home page
model_accuracy = accuracy_score(y_test, model.predict(X_test_scaled))

# SIDEBAR

st.sidebar.title("Navigation")

menu = st.sidebar.selectbox(
    "Select Menu",
    [
        "Home",
        "Insights",
        "Visualizations",
        "Prediction",
        "Model Performance"
    ]
)


# HOME PAGE


if menu == "Home":

    st.title("🏦 Bank Customer Churn Prediction Dashboard")

    st.markdown("Machine Learning Project for Customer Churn")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Customers",
        len(df)
    )

    col2.metric(
        "Total Churned",
        df['churn'].sum()
    )

    col3.metric(
        "Churn Rate",
        f"{round(df['churn'].mean() * 100, 2)}%"
    )

    col4.metric(
        "Random Forest Accuracy",
        f"{round(model_accuracy * 100, 2)}%"
    )

    st.subheader("Raw Data Snapshot")
    st.dataframe(df.head())


# INSIGHTS PAGE


elif menu == "Insights":

    st.title("Business Insights")

    st.success(
        "Customers with lower credit scores and higher ages tend to churn more."
    )

    st.success(
        "Inactive members show a higher propensity to churn."
    )

    st.success(
        "Customers with very low or zero balance are more likely to churn."
    )

    st.success(
        "Geographical location (country) also plays a role in churn behavior."
    )


# VISUALIZATION PAGE


elif menu == "Visualizations":

    st.title("Data Visualizations")

    fig1 = px.histogram(
        df,
        x='age',
        color='churn',
        barmode='group',
        title='Age Distribution by Churn'
    )

    st.plotly_chart(fig1)

    fig2 = px.box(
        df,
        x='churn',
        y='balance',
        title='Balance Distribution by Churn'
    )

    st.plotly_chart(fig2)

    fig3 = px.pie(
        df,
        names=le_gender.inverse_transform(df['gender'].unique()),
        title='Gender Distribution',
        values=df['gender'].value_counts().values
    )

    st.plotly_chart(fig3)

    fig4 = px.imshow(
        df.corr(numeric_only=True),
        text_auto=True,
        title='Correlation Heatmap'
    )

    st.plotly_chart(fig4)


# PREDICTION PAGE


elif menu == "Prediction":

    st.title("Predict Customer Churn")

    st.write("Adjust the parameters below to predict if a customer will churn.")

    # Get original country and gender names for selectbox
    original_countries = le_country.inverse_transform(df['country'].unique())
    original_genders = le_gender.inverse_transform(df['gender'].unique())

    credit_score = st.slider(
        "Credit Score",
        350, 850, 650
    )

    country_name = st.selectbox(
        "Country",
        original_countries
    )
    # Encode selected country name back to numerical
    country = le_country.transform([country_name])[0]

    gender_name = st.selectbox(
        "Gender",
        original_genders
    )
    # Encode selected gender name back to numerical
    gender = le_gender.transform([gender_name])[0]

    age = st.slider(
        "Age",
        18, 92, 35
    )

    tenure = st.slider(
        "Tenure (Years)",
        0, 10, 5
    )

    balance = st.slider(
        "Balance",
        0.0, 250000.0, 75000.0
    )

    products_number = st.slider(
        "Number of Products",
        1, 4, 1
    )

    credit_card_status = st.radio(
        "Has Credit Card?",
        [1, 0],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

    active_member_status = st.radio(
        "Is Active Member?",
        [1, 0],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

    estimated_salary = st.slider(
        "Estimated Salary",
        1.0, 200000.0, 100000.0
    )

    if st.button("Predict Churn"):

        input_data = np.array([[
            credit_score,
            country,
            gender,
            age,
            tenure,
            balance,
            products_number,
            credit_card_status,
            active_member_status,
            estimated_salary
        ]])

        scaled_input_data = scaler.transform(input_data)

        prediction = model.predict(scaled_input_data)[0]
        prediction_proba = model.predict_proba(scaled_input_data)[0][1]

        if prediction == 1:
            st.error(f'This customer is likely to churn! (Probability: {prediction_proba:.2f})')
            st.write("Consider offering incentives to retain this customer.")
        else:
            st.success(f'This customer is unlikely to churn. (Probability: {prediction_proba:.2f})')
            st.write("Continue to provide excellent service.")


# MODEL COMPARISON PAGE


elif menu == "Model Performance":

    st.title("Model Performance Comparison")

    # Accuracies from the user's notebook execution (as percentages)
    comparison = pd.DataFrame({
        'Model': [
            'Logistic Regression',
            'Decision Tree (Tuned)',
            'Random Forest',
            'XGBoost',
            'Deep Learning'
        ],
        'Accuracy (%)': [
            81.55,
            85.75,
            86.45,
            85.55,
            86.26
        ]
    })

    fig = px.bar(
        comparison,
        x='Model',
        y='Accuracy (%)',
        title='Accuracy of Different Models'
    )

    st.plotly_chart(fig)

    st.dataframe(comparison)