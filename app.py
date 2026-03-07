from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="BigMart Sales Predictor",
    page_icon="📈",
    layout="centered",
)

st.title("BigMart Sales Prediction")
st.write("Enter product and outlet details to estimate expected sales.")

MODEL_PATH = Path("models") / "bigmart_model.pkl"


@st.cache_resource
def load_pipeline(model_path: Path):
    """Load and cache the trained pipeline once per session."""
    return joblib.load(model_path)


def get_feature_importance_df(pipeline) -> pd.DataFrame:
    """Extract and aggregate feature importances by original feature groups."""
    model = pipeline.named_steps["model"]
    preprocessor = pipeline.named_steps["preprocessor"]

    if not hasattr(model, "feature_importances_"):
        return pd.DataFrame(columns=["Feature", "Importance"])

    importances = model.feature_importances_
    feature_names = preprocessor.get_feature_names_out()

    categorical_features: list[str] = []
    for name, _, columns in preprocessor.transformers_:
        if name == "cat":
            categorical_features = [str(column) for column in columns]

    feature_importance_df = pd.DataFrame(
        {
            "Feature": feature_names,
            "Importance": importances,
        }
    )

    def to_base_feature(feature_name: str) -> str:
        cleaned_name = feature_name.split("__", maxsplit=1)[-1]

        for categorical_feature in categorical_features:
            if cleaned_name.startswith(f"{categorical_feature}_"):
                return categorical_feature

        if cleaned_name == "Item_Visibility_interpolate":
            return "Item_Visibility"

        return cleaned_name

    feature_importance_df["Feature"] = feature_importance_df["Feature"].astype(str).map(to_base_feature)
    feature_importance_df = (
    feature_importance_df.groupby("Feature", as_index=False)["Importance"]
    .sum()
)

# keep only the business-relevant features
    important_features = [
        "Item_MRP",
        "Outlet_Type",
        "Outlet_Location_Type",
        "Item_Type",
        "Item_Visibility",
        "Item_Fat_Content",
    ]

    feature_importance_df = feature_importance_df[
    feature_importance_df["Feature"].isin(important_features)
]

# enforce desired display order
    feature_order = [
        "Item_MRP",
        "Outlet_Type",
        "Outlet_Location_Type",
        "Item_Type",
        "Item_Visibility",
        "Item_Fat_Content",
    ]

    feature_importance_df["Feature"] = pd.Categorical(
        feature_importance_df["Feature"],
        categories=feature_order,
        ordered=True
    )

    feature_importance_df = feature_importance_df.sort_values("Feature").reset_index(drop=True)
    return feature_importance_df


tab_prediction, tab_insights = st.tabs(["Sales Prediction", "Model Insights"])

with tab_prediction:
    col_product, col_outlet = st.columns(2)

    with col_product:
        st.subheader("Product Details")
        item_weight = st.number_input("Item_Weight", min_value=0.0, value=12.0, step=0.1)
        item_fat_content = st.selectbox("Item_Fat_Content", ["Low Fat", "Regular"])
        item_visibility = st.number_input("Item_Visibility", min_value=0.0, value=0.05, step=0.001, format="%.3f")
        item_type = st.selectbox(
            "Item_Type",
            [
                "Dairy",
                "Soft Drinks",
                "Meat",
                "Fruits and Vegetables",
                "Household",
                "Baking Goods",
                "Snack Foods",
            ],
        )
        item_mrp = st.number_input("Item_MRP", min_value=0.0, value=150.0, step=1.0)

    with col_outlet:
        st.subheader("Outlet Details")
        outlet_identifier = st.selectbox(
            "Outlet_Identifier",
            ["OUT010", "OUT013", "OUT017", "OUT018", "OUT019", "OUT027", "OUT035", "OUT045", "OUT046", "OUT049"],
        )
        outlet_size = st.selectbox("Outlet_Size", ["Small", "Medium", "High"])
        outlet_location_type = st.selectbox("Outlet_Location_Type", ["Tier 1", "Tier 2", "Tier 3"])
        outlet_type = st.selectbox(
            "Outlet_Type",
            ["Supermarket Type1", "Supermarket Type2", "Supermarket Type3", "Grocery Store"],
        )

    if st.button("Predict Sales"):
        if not MODEL_PATH.exists():
            st.error(f"Model not found at: {MODEL_PATH}")
        else:
            # Build inference payload while preserving fields expected by the trained pipeline.
            input_df = pd.DataFrame(
                [
                    {
                        "Item_Identifier": "FDX00",
                        "Item_Weight": item_weight,
                        "Item_Fat_Content": item_fat_content,
                        "Item_Visibility": item_visibility,
                        "Item_Visibility_interpolate": item_visibility,
                        "Item_Type": item_type,
                        "Item_MRP": item_mrp,
                        "Outlet_Identifier": outlet_identifier,
                        "Outlet_Size": outlet_size,
                        "Outlet_Location_Type": outlet_location_type,
                        "Outlet_Type": outlet_type,
                        "Outlet_Age": 15,
                    }
                ]
            )

            pipeline = load_pipeline(MODEL_PATH)
            prediction = pipeline.predict(input_df)[0]
            st.success(f"Estimated Sales: ₹{prediction:,.2f}")

with tab_insights:
    st.subheader("Model Insights")
    st.write("Best model name: **XGBRegressor**")
    st.write("Test R2 score: **0.61**")
    st.write("Cross-validation R2: **0.59**")

    st.subheader("Top Most Influential Features")

    if not MODEL_PATH.exists():
        st.error(f"Model not found at: {MODEL_PATH}")
    else:
        pipeline = load_pipeline(MODEL_PATH)
        feature_importance_df = get_feature_importance_df(pipeline)

        if feature_importance_df.empty:
            st.info("Feature importance is not available for this model.")
        else:
            
            import altair as alt

            chart = alt.Chart(feature_importance_df).mark_bar().encode(
                x=alt.X("Importance:Q", title="Importance"),
                y=alt.Y("Feature:N", sort="-x", title="Feature")
            )

            st.altair_chart(chart, use_container_width=True)

            st.dataframe(feature_importance_df)