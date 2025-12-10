import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline

# =============================
# PAGE CONFIG
# =============================
st.set_page_config(
    page_title="E-Commerce Customer Dashboard (with Auto-Model)",
    page_icon="🛍️",
    layout="wide"
)

# =============================
# LOAD DATA
# =============================
@st.cache_data
def load_data(path="ecommerce_customer_behavior_dataset_v2.csv"):
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    return df

df = load_data()


# =============================
# FEATURE ENGINEERING FOR MODEL
# =============================
def build_model_dataset(df_raw):
    df_fe = df_raw.copy()

    # Add time features
    df_fe["year"] = df_fe["Date"].dt.year
    df_fe["month"] = df_fe["Date"].dt.month
    df_fe["day"] = df_fe["Date"].dt.day
    df_fe["day_of_week"] = df_fe["Date"].dt.day_name()

    # Create age group
    bins = [0, 20, 30, 40, 50, 60, 200]
    labels = ["<20", "20-29", "30-39", "40-49", "50-59", "60+"]
    df_fe["age_group"] = pd.cut(df_fe["Age"], bins=bins, labels=labels)

    # Drop unused columns
    drop_cols = ["Order_ID", "Customer_ID", "Date", "Unit_Price", "week"]
    for col in drop_cols:
        if col in df_fe.columns:
            df_fe = df_fe.drop(columns=col)

    # Convert categorical columns to string (fix Unknown error)
    cat_cols = [
        "Gender", "City", "Product_Category", "Payment_Method",
        "Device_Type", "day_of_week", "age_group"
    ]

    for c in cat_cols:
        df_fe[c] = df_fe[c].astype(str).fillna("Unknown")

    # Numeric fix
    num_cols = [
        "Age", "Quantity", "Discount_Amount", "Total_Amount",
        "Session_Duration_Minutes", "Pages_Viewed", "Delivery_Time_Days",
        "Customer_Rating", "year", "month", "day"
    ]
    for c in num_cols:
        df_fe[c] = pd.to_numeric(df_fe[c], errors="coerce").fillna(0)

    return df_fe


df_fe = build_model_dataset(df)


# =============================
# FINAL FEATURE LIST
# =============================
numeric_cols = [
    "Age", "Quantity", "Discount_Amount", "Total_Amount",
    "Session_Duration_Minutes", "Pages_Viewed", "Delivery_Time_Days",
    "Customer_Rating", "year", "month", "day"
]

categorical_cols = [
    "Gender", "City", "Product_Category", "Payment_Method",
    "Device_Type", "day_of_week", "age_group"
]

target_col = "Is_Returning_Customer"


# =============================
# TRAIN MODEL (CACHED)
# =============================
@st.cache_resource
def train_model(df_model):

    X = df_model[numeric_cols + categorical_cols]
    y = df_model[target_col].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),

        ]
    )

    pipeline = Pipeline([
        ("pre", preprocessor),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))
    ])

    pipeline.fit(X_train, y_train)

    probs = pipeline.predict_proba(X_test)[:, 1]

    auc = roc_auc_score(y_test, probs)

    threshold = 0.8
    preds = (probs >= threshold).astype(int)

    return pipeline, threshold, auc


with st.spinner("Training model otomatis..."):
    pipeline, threshold, auc_score = train_model(df_fe)


# =============================
# SIDEBAR NAVIGATION
# =============================
st.sidebar.title("🧭 Navigasi")
menu = st.sidebar.radio("Pilih Halaman:", ["Dashboard", "Data", "Predict"])

st.sidebar.markdown("---")
st.sidebar.header("🔎 Filter")

return_filter = st.sidebar.multiselect("Returning:", [True, False], default=[True, False])

city_filter = st.sidebar.multiselect("City:", df["City"].unique(), default=list(df["City"].unique()))
category_filter = st.sidebar.multiselect("Product Category:", df["Product_Category"].unique(), default=list(df["Product_Category"].unique()))
gender_filter = st.sidebar.multiselect("Gender:", df["Gender"].unique(), default=list(df["Gender"].unique()))
device_filter = st.sidebar.multiselect("Device Type:", df["Device_Type"].unique(), default=list(df["Device_Type"].unique()))

filtered_df = df[
    (df["City"].isin(city_filter)) &
    (df["Product_Category"].isin(category_filter)) &
    (df["Gender"].isin(gender_filter)) &
    (df["Device_Type"].isin(device_filter)) &
    (df["Is_Returning_Customer"].isin(return_filter))
]


# =============================
# DASHBOARD PAGE
# =============================
if menu == "Dashboard":
    st.title("📊 E-Commerce Customer Behaviour Dashboard")

    total_revenue = filtered_df["Total_Amount"].sum()
    avg_rating = filtered_df["Customer_Rating"].mean()
    returning_rate = filtered_df["Is_Returning_Customer"].mean() * 100
    avg_session = filtered_df["Session_Duration_Minutes"].mean()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Revenue", f"${total_revenue:,.0f}")
    col2.metric("Avg Rating", f"{avg_rating:.2f}/5")
    col3.metric("Returning Rate", f"{returning_rate:.1f}%")
    col4.metric("Avg Session", f"{avg_session:.1f} min")

    st.markdown("---")

    tab1, tab2, tab3, tab4 = st.tabs(["Product", "Customer", "Returning", "Time Series"])

    # PRODUCT TAB
    with tab1:
        st.subheader("Penjualan per Kategori Produk")
        fig, ax = plt.subplots()
        sns.barplot(data=filtered_df, x="Product_Category", y="Total_Amount", estimator=sum, ax=ax)
        plt.xticks(rotation=45)
        st.pyplot(fig)

        st.subheader("Distribusi Quantity")
        fig, ax = plt.subplots()
        sns.histplot(filtered_df["Quantity"], kde=True, ax=ax)
        st.pyplot(fig)

    # CUSTOMER TAB
    with tab2:
        st.subheader("Distribusi Umur")
        fig, ax = plt.subplots()
        sns.histplot(filtered_df["Age"], kde=True, ax=ax)
        st.pyplot(fig)

        st.subheader("Distribusi Rating")
        fig, ax = plt.subplots()
        sns.histplot(filtered_df["Customer_Rating"], kde=True, ax=ax)
        st.pyplot(fig)

        st.subheader("Distribusi Session Duration")
        fig, ax = plt.subplots()
        sns.histplot(filtered_df["Session_Duration_Minutes"], kde=True, ax=ax)
        st.pyplot(fig)

    # RETURNING TAB
    with tab3:
        st.subheader("Returning vs Not Returning")
        fig, ax = plt.subplots()
        sns.countplot(data=filtered_df, x="Is_Returning_Customer", palette="coolwarm", ax=ax)
        ax.set_xticklabels(["Not Returning", "Returning"])
        st.pyplot(fig)

        st.subheader("Per Product Category")
        fig, ax = plt.subplots()
        sns.countplot(data=filtered_df, x="Product_Category", hue="Is_Returning_Customer", ax=ax)
        plt.xticks(rotation=45)
        st.pyplot(fig)
    
        # =======================
        # 2. Device Type
        # =======================
        st.markdown("---")
        st.subheader("Returning vs Not Returning by Device Type")

        fig, ax = plt.subplots(figsize=(7, 4))
        sns.countplot(
            data=filtered_df,
            x="Device_Type",
            hue="Is_Returning_Customer",
            ax=ax
        )
        plt.xticks(rotation=45)
        st.pyplot(fig)


        # =======================
        # 3. Age Group
        # =======================
        st.markdown("---")
        st.subheader("Returning vs Not Returning by Age Group")

        viz_df = filtered_df.copy()
        viz_df["Age_Group"] = pd.cut(
            viz_df["Age"],
            bins=[0, 20, 30, 40, 50, 60, 120],
            labels=["<20", "20–29", "30–39", "40–49", "50–59", "60+"]
        )

        fig, ax = plt.subplots(figsize=(7, 4))
        sns.countplot(
            data=viz_df,
            x="Age_Group",
            hue="Is_Returning_Customer",
            ax=ax
        )
        st.pyplot(fig)


        # =======================
        # 4. Payment Method
        # =======================
        st.markdown("---")
        st.subheader("Returning vs Not Returning by Payment Method")

        fig, ax = plt.subplots(figsize=(7, 4))
        sns.countplot(
            data=filtered_df,
            x="Payment_Method",
            hue="Is_Returning_Customer",
            ax=ax
        )
        plt.xticks(rotation=45)
        st.pyplot(fig)


        # =======================
        # 5. City
        # =======================
        st.markdown("---")
        st.subheader("Returning vs Not Returning by City")

        fig, ax = plt.subplots(figsize=(10, 4))
        sns.countplot(
            data=filtered_df,
            x="City",
            hue="Is_Returning_Customer",
            ax=ax
        )
        plt.xticks(rotation=45)
        st.pyplot(fig)


    # TIME SERIES TAB
    with tab4:
        st.subheader("Revenue Over Time")
        daily_sales = filtered_df.groupby("Date")["Total_Amount"].sum().reset_index()
        st.line_chart(daily_sales, x="Date", y="Total_Amount")

        st.subheader("Orders Over Time")
        daily_orders = filtered_df.groupby("Date")["Order_ID"].count().reset_index()
        st.line_chart(daily_orders, x="Date", y="Order_ID")



# =============================
# DATA PAGE
# =============================
elif menu == "Data":
    st.title("📄 Dataset Overview")
    st.dataframe(filtered_df.head())

    st.subheader("Summary Statistics")
    st.dataframe(filtered_df.describe(include="all").T)

    st.subheader("Model Performance")
    st.write(f"AUC Score: **{auc_score:.4f}**")
    st.write(f"Threshold digunakan: **{threshold}**")



# =============================
# PREDICT PAGE
# =============================
elif menu == "Predict":
    st.title("🔮 Prediction – Returning Customer")

    user_date = st.date_input("Order Date")
    dt = pd.to_datetime(user_date)

    # Numeric
    age = st.number_input("Age", 18, 80)
    quantity = st.number_input("Quantity", 1, 20)
    discount = st.number_input("Discount Amount", 0.0)
    total = st.number_input("Total Amount", 0.0)
    session = st.number_input("Session Duration", 1, 500)
    pages = st.number_input("Pages Viewed", 1, 200)
    delivery = st.number_input("Delivery Time (days)", 1, 60)
    rating = st.number_input("Customer Rating", 1, 5)

    # Categorical
    gender = st.selectbox("Gender", df["Gender"].unique())
    city = st.selectbox("City", df["City"].unique())
    category = st.selectbox("Product Category", df["Product_Category"].unique())
    payment = st.selectbox("Payment Method", df["Payment_Method"].unique())
    device = st.selectbox("Device Type", df["Device_Type"].unique())

    # Derived
    day_of_week = dt.day_name()

    # Age group again
    if age < 20:
        age_group = "<20"
    elif age < 30:
        age_group = "20-29"
    elif age < 40:
        age_group = "30-39"
    elif age < 50:
        age_group = "40-49"
    elif age < 60:
        age_group = "50-59"
    else:
        age_group = "60+"

    input_df = pd.DataFrame([{
        "Age": age,
        "Quantity": quantity,
        "Discount_Amount": discount,
        "Total_Amount": total,
        "Session_Duration_Minutes": session,
        "Pages_Viewed": pages,
        "Delivery_Time_Days": delivery,
        "Customer_Rating": rating,
        "year": dt.year,
        "month": dt.month,
        "day": dt.day,

        "Gender": gender,
        "City": city,
        "Product_Category": category,
        "Payment_Method": payment,
        "Device_Type": device,
        "day_of_week": day_of_week,
        "age_group": age_group
    }])

    st.write("### Input Preview")
    st.dataframe(input_df)

    if st.button("🔍 Predict"):
        proba = pipeline.predict_proba(input_df)[0, 1]
        pred = int(proba >= threshold)

        st.subheader("🔎 Hasil Prediksi")
        st.write(f"Probabilitas Returning: **{proba:.4f}**")

        if pred == 1:
            st.success("Customer diprediksi **Returning** ✔")
        else:
            st.error("Customer diprediksi **TIDAK Returning** ✖")

