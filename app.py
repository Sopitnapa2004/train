import streamlit as st
import pandas as pd
import numpy as np

import plotly.express as px
import plotly.graph_objects as go

from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="Chiller Analytics",
    layout="wide"
)

# =========================
# LOAD DATA
# =========================
@st.cache_data
def load_data():
    df = pd.read_excel("CHILLER.xlsx", sheet_name="อื่นๆ")
    df.columns = [str(c).replace('\n', ' ').strip() for c in df.columns]
    return df

df = load_data()

# =========================
# SIDEBAR
# =========================
st.sidebar.title("CONTROL PANEL")

hvac_p = [c for c in df.columns if 'HVAC' in c and 'Power' in c]
proc_p = [c for c in df.columns if 'PROCESS' in c and 'Power' in c]
hvac_c = [c for c in df.columns if 'HVAC' in c and 'Capacity' in c]
proc_c = [c for c in df.columns if 'PROCESS' in c and 'Capacity' in c]

target = st.sidebar.selectbox("Select Machine", proc_p)

# =========================
# CLEAN DATA
# =========================
all_cols = hvac_p + proc_p + hvac_c + proc_c
df_clean = df.dropna(subset=all_cols)
df_clean = df_clean[(df_clean[all_cols] > 0).all(axis=1)]

# =========================
# MODEL
# =========================
X = df_clean[[c for c in all_cols if c != target]]
y = df_clean[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = XGBRegressor(n_estimators=300, learning_rate=0.05)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# =========================
# KPI SECTION
# =========================
hvac_eff = df_clean[hvac_p].sum(axis=1) / df_clean[hvac_c].sum(axis=1)
proc_eff = df_clean[proc_p].sum(axis=1) / df_clean[proc_c].sum(axis=1)

st.markdown("## 📊 Executive Overview")

k1, k2, k3, k4 = st.columns(4)

k1.metric("HVAC Efficiency", f"{hvac_eff.mean():.3f}")
k2.metric("Process Efficiency", f"{proc_eff.mean():.3f}")
k3.metric("R² Score", f"{r2_score(y_test, y_pred):.3f}")
k4.metric("MAE", f"{mean_absolute_error(y_test, y_pred):.2f} kW")

st.markdown("---")

# =========================
# CHART SECTION 1
# =========================
c1, c2 = st.columns(2)

with c1:
    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(y=y_test.values[:100], name="Actual"))
    fig1.add_trace(go.Scatter(y=y_pred[:100], name="Predicted"))

    fig1.update_layout(
        title="Prediction vs Actual",
        template="plotly_dark"
    )
    st.plotly_chart(fig1, use_container_width=True)

with c2:
    eff_df = pd.concat([
        pd.DataFrame({'Efficiency': hvac_eff, 'Zone': 'HVAC'}),
        pd.DataFrame({'Efficiency': proc_eff, 'Zone': 'PROCESS'})
    ])

    fig2 = px.box(eff_df, x='Zone', y='Efficiency', title="Efficiency Comparison", template="plotly_dark")
    st.plotly_chart(fig2, use_container_width=True)

# =========================
# CHART SECTION 2
# =========================
c3, c4 = st.columns(2)

with c3:
    feat_importances = pd.Series(model.feature_importances_, index=X.columns).nlargest(10)

    fig3 = px.bar(
        x=feat_importances.values,
        y=feat_importances.index,
        orientation='h',
        title="Top Energy Drivers",
        template="plotly_dark"
    )
    st.plotly_chart(fig3, use_container_width=True)

with c4:
    error = y_test - y_pred

    fig4 = px.histogram(error, nbins=50, title="Error Distribution", template="plotly_dark")
    st.plotly_chart(fig4, use_container_width=True)

# =========================
# FOOTER
# =========================
st.markdown("---")
st.caption("AI Chiller Optimization Dashboard | Developed for Industrial Energy Analysis")