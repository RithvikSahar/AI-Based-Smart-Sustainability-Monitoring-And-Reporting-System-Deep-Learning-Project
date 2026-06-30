# ============================================================
# EcoVision AI
# Smart Sustainability Monitoring & Reporting System
#
# Complete Unified Application File (Parts 1, 2, & 3)
# ============================================================

import os
import io
import json
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

from ai.predict import SustainabilityPredictor, FEATURE_COLUMNS
from ai.utils import (
    sustainability_rating,
    generate_recommendations,
    dashboard_summary,
    carbon_level,
    kpi_color
)

# ------------------------------------------------------------
# Page Configuration
# ------------------------------------------------------------
st.set_page_config(
    page_title="EcoVision AI",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------------------------------------------------
# Project Paths
# ------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
CSS_FILE = PROJECT_ROOT / "assets" / "style.css"
MODEL_FILE = PROJECT_ROOT / "models" / "sustainability_model.pth"
DATA_PATH = PROJECT_ROOT / "data" / "sustainability_dataset.csv"
HISTORY_PATH = PROJECT_ROOT / "models" / "training_history.json"

# ------------------------------------------------------------
# Load CSS
# ------------------------------------------------------------
def load_css():
    if CSS_FILE.exists():
        with open(CSS_FILE, "r", encoding="utf-8") as css:
            st.markdown(
                f"<style>{css.read()}</style>",
                unsafe_allow_html=True
            )
load_css()

# ------------------------------------------------------------
# Session State Initialization
# ------------------------------------------------------------
if "prediction" not in st.session_state:
    st.session_state.prediction = None

if "recommendations" not in st.session_state:
    st.session_state.recommendations = []

if "dashboard_data" not in st.session_state:
    st.session_state.dashboard_data = {}

if "uploaded_dataframe" not in st.session_state:
    st.session_state.uploaded_dataframe = None

# ------------------------------------------------------------
# Predictor Model Initialization
# ------------------------------------------------------------
predictor = None
if MODEL_FILE.exists():
    try:
        predictor = SustainabilityPredictor()
    except Exception as e:
        st.sidebar.error("Unable to load AI model.")
        st.sidebar.code(str(e))
else:
    st.sidebar.warning("AI model not found.\n\nRun train.py first.")

# ------------------------------------------------------------
# Sidebar Layout
# ------------------------------------------------------------
with st.sidebar:
    st.markdown("# 🌱 EcoVision AI")
    st.markdown("---")
    page = st.radio(
        "Navigation",
        [
            "🏠 Dashboard",
            "🤖 AI Prediction",
            "📂 Batch Prediction",
            "📈 Analytics",
            "📄 Report"
        ]
    )
    st.markdown("---")
    st.caption("Deep Learning Sustainability Platform")

# ------------------------------------------------------------
# UI Components & Global Helper Elements
# ------------------------------------------------------------
def hero_header():
    st.markdown(
        """
        <div class="glass-card fade-in">
            <h1 class="main-title">🌱 EcoVision AI</h1>
            <p class="subtitle">
                Smart Sustainability Monitoring & Reporting System powered by Deep Learning.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

def metric_card(title, value, color="#4ade80"):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">{title}</div>
            <div class="metric-value" style="color:{color};">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

def section_title(title):
    st.markdown(
        f"<h2 style='color:white; margin-top:20px;'>{title}</h2>",
        unsafe_allow_html=True
    )

def no_prediction():
    st.info("No prediction available. Navigate to AI Prediction and generate a sustainability score.")

# ------------------------------------------------------------
# Plotly Chart Generation Layouts
# ------------------------------------------------------------
def sustainability_gauge(score):
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": "%", "font": {"size": 42}},
            title={"text": "Sustainability Score", "font": {"size": 24}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#22c55e"},
                "steps": [
                    {"range": [0, 40], "color": "#ef4444"},
                    {"range": [40, 60], "color": "#fb923c"},
                    {"range": [60, 80], "color": "#facc15"},
                    {"range": [80, 100], "color": "#22c55e"}
                ]
            }
        )
    )
    fig.update_layout(
        template="plotly_dark",
        height=400,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=20, r=20, t=60, b=20)
    )
    return fig

def radar_chart(values):
    labels = ["Electricity", "Water", "Fuel", "Solar", "Waste", "Recycling"]
    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=values,
            theta=labels,
            fill="toself",
            name="Performance Profile",
            line=dict(color="#4ade80")
        )
    )
    fig.update_layout(
        template="plotly_dark",
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100]),
            bgcolor='rgba(15, 29, 52, 0.6)'
        ),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        showlegend=False,
        height=400
    )
    return fig

def energy_pie_chart(renewable, non_renewable):
    fig = px.pie(
        names=["Renewable Share", "Grid Non-Renewable"],
        values=[renewable, max(non_renewable, 0)],
        hole=0.55,
        color_discrete_sequence=["#22c55e", "#ef4444"]
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        height=400
    )
    return fig

def carbon_bar(carbon):
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=["Carbon Footprint"],
            y=[carbon],
            marker_color="#fb923c",
            width=0.4
        )
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        height=350,
        yaxis_title="Metric Tons (MT CO₂e)"
    )
    return fig

def trend_chart(score):
    history = [
        max(score - 18, 0),
        max(score - 12, 0),
        max(score - 8, 0),
        max(score - 4, 0),
        score
    ]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=["Q1 Baseline", "Q2 Assessment", "Q3 Review", "Last Month", "Current Audit"],
            y=history,
            mode="lines+markers",
            line=dict(color="#22c55e", width=3),
            marker=dict(size=8, color="#ffffff")
        )
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        height=350,
        title="Simulated Institutional KPI Optimization Path"
    )
    return fig

def score_color(score):
    if score >= 85: return "#22c55e"
    elif score >= 70: return "#84cc16"
    elif score >= 55: return "#facc15"
    elif score >= 40: return "#fb923c"
    return "#ef4444"

def grade(score):
    if score >= 90: return "A+"
    elif score >= 80: return "A"
    elif score >= 70: return "B"
    elif score >= 60: return "C"
    elif score >= 50: return "D"
    return "F"

def benchmark(score):
    industry_average = 72
    if score >= industry_average:
        return "Above Industry Average", "#22c55e"
    return "Below Industry Average", "#ef4444"

def recommendation_cards(recommendations):
    for item in recommendations:
        st.markdown(
            f"""
            <div class="recommend-card">
                ✅ {item}
            </div>
            """,
            unsafe_allow_html=True
        )

# ------------------------------------------------------------
# REPORTLAB CUSTOM GENERATOR (For Tab 5 / Report Export)
# ------------------------------------------------------------
def build_pdf_document(raw_data, score, summary_meta):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=letter,
        rightMargin=45, leftMargin=45, topMargin=45, bottomMargin=45
    )
    styles = getSampleStyleSheet()
    
    title_style = ParagraphStyle(
        'DocTitle', parent=styles['Heading1'], fontSize=24, leading=28,
        textColor=colors.HexColor('#12284B'), spaceAfter=15
    )
    sec_style = ParagraphStyle(
        'SectionHeader', parent=styles['Heading2'], fontSize=14, leading=18,
        textColor=colors.HexColor('#0F1D34'), spaceBefore=15, spaceAfter=8
    )
    body_style = ParagraphStyle(
        'StandardBody', parent=styles['Normal'], fontSize=10, leading=14,
        textColor=colors.HexColor('#333333')
    )
    
    story = []
    story.append(Paragraph("🌱 EcoVision AI — Environmental Performance Evaluation", title_style))
    story.append(Paragraph(f"<b>Audit Run Timestamp:</b> {summary_meta['generated_at']}", body_style))
    story.append(Spacer(1, 15))
    
    # Overview Summary Table Configuration
    score_hex = summary_meta['theme_color']
    kpi_table_data = [
        [Paragraph("<b>Evaluation Standard</b>", body_style), Paragraph("<b>Performance Result</b>", body_style)],
        [Paragraph("AI Model Predicted Index", body_style), Paragraph(f"<font color='{score_hex}'><b>{score:.2f} / 100</b></font>", body_style)],
        [Paragraph("Sustainability Performance Bracket", body_style), Paragraph(f"<b>{summary_meta['rating']}</b>", body_style)],
        [Paragraph("Carbon Level Classification", body_style), Paragraph(f"<b>{summary_meta['carbon_level']}</b>", body_style)]
    ]
    t_kpi = Table(kpi_table_data, colWidths=[250, 250])
    t_kpi.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (1,0), colors.HexColor('#F3F4F6')),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#D1D5DB')),
        ('PADDING', (0,0), (-1,-1), 8),
    ]))
    story.append(t_kpi)
    
    # Feature Vector Parameters Data Block
    story.append(Spacer(1, 15))
    story.append(Paragraph("System Input Workspace Parameters", sec_style))
    
    param_table_data = [[Paragraph("<b>Environmental Asset Vector Metric</b>", body_style), Paragraph("<b>Quantity Recorded</b>", body_style)]]
    for key, val in raw_data.items():
        clean_lbl = key.replace('_', ' ')
        param_table_data.append([Paragraph(clean_lbl, body_style), Paragraph(f"{val:,.2f}", body_style)])
        
    t_param = Table(param_table_data, colWidths=[300, 200])
    t_param.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (1,0), colors.HexColor('#F9FAFB')),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#E5E7EB')),
        ('PADDING', (0,0), (-1,-1), 5),
    ]))
    story.append(t_param)
    
    doc.build(story)
    buffer.seek(0)
    return buffer

# ============================================================
# MAIN ROUTING ROUTINE (PART 3 CONTROLLER)
# ============================================================
hero_header()

if predictor is None:
    st.error("🚨 Workspace execution locked. Initialize your weights profile model state via terminal first: `python train.py`")
    st.stop()

# ------------------------------------------------------------
# VIEW 1: HOME EXECUTIVE DASHBOARD
# ------------------------------------------------------------
if page == "🏠 Dashboard":
    if st.session_state.prediction is None:
        no_prediction()
    else:
        st.markdown(f"### Performance Overview Dashboard")
        meta = st.session_state.dashboard_data
        
        # Row 1 - KPI Summary Cards Layout
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            metric_card("Sustainability Index", f"{st.session_state.prediction:.1f}%", meta['theme_color'])
        with c2:
            metric_card("Performance Rating", meta['rating'], meta['theme_color'])
        with c3:
            metric_card("Carbon Level", meta['carbon_level'], "#fb923c" if meta['carbon_level'] == "Moderate" else ("#ef4444" if meta['carbon_level'] == "High" else "#22c55e"))
        with c4:
            bench_txt, bench_col = benchmark(st.session_state.prediction)
            metric_card("Industry Benchmark", bench_txt, bench_col)
            
        # Row 2 - Statistical Visual Components
        st.markdown("---")
        g1, g2 = st.columns(2)
        with g1:
            st.plotly_chart(sustainability_gauge(st.session_state.prediction), use_container_width=True)
        with g2:
            # Map raw slider parameters down to 0-100 scaling bounds for the radar chart visualization
            raw_inputs = st.session_state.raw_features
            norm_values = [
                ((raw_inputs['Electricity_kWh'] - 1500) / 23500) * 100,
                ((raw_inputs['Water_Usage_L'] - 8000) / 112000) * 100,
                ((raw_inputs['Fuel_Consumption_L'] - 100) / 3400) * 100,
                (raw_inputs['Solar_Energy_kWh'] / 18000) * 100,
                ((raw_inputs['Waste_Generated_kg'] - 80) / 4420) * 100,
                raw_inputs['Recycling_Rate']
            ]
            st.plotly_chart(radar_chart(norm_values), use_container_width=True)
            
        # Row 3 - Dynamic Energy Composition Split
        st.markdown("---")
        g3, g4 = st.columns(2)
        with g3:
            st.markdown("##### Energy Sourcing Composition Matrix")
            st.plotly_chart(energy_pie_chart(raw_inputs['Renewable_Energy_Percentage'], 100 - raw_inputs['Renewable_Energy_Percentage']), use_container_width=True)
        with g4:
            st.markdown("##### Emissions Intensity Profile & Optimization Track")
            st.plotly_chart(trend_chart(st.session_state.prediction), use_container_width=True)

# ------------------------------------------------------------
# VIEW 2: SINGLE ASSET INFERENCE SANDBOX
# ------------------------------------------------------------
elif page == "🤖 AI Prediction":
    section_title("Real-Time ESG Diagnostics Sandbox")
    st.write("Adjust configuration matrices below to calculate instantaneous impacts on your facility score.")
    
    with st.form("inference_form"):
        col_f1, col_f2, col_f3 = st.columns(3)
        
        with col_f1:
            st.markdown("##### Resource Consumptions")
            elec = st.slider("Electricity Demand Baseline (kWh)", 1500.0, 25000.0, 12000.0, step=250.0)
            water = st.slider("Water System Intake Volume (Liters)", 8000.0, 120000.0, 50000.0, step=1000.0)
            fuel = st.slider("Fuel Sourcing Demands (Liters)", 100.0, 3500.0, 800.0, step=50.0)
            
        with col_f2:
            st.markdown("##### Renewables & Waste Management")
            solar = st.slider("Solar Infrastructure Array Yield (kWh)", 0.0, 18000.0, 4000.0, step=200.0)
            waste = st.slider("Solid Waste Aggregates Profile (kg)", 80.0, 4500.0, 1100.0, step=50.0)
            recycling = st.slider("Facility Recycling Rate Efficiency (%)", 5.0, 98.0, 60.0, step=1.0)
            renew_pct = st.slider("Grid Renewable Sourcing Volume (%)", 0.0, 100.0, 35.0, step=1.0)
            
        with col_f3:
            st.markdown("##### Structural Workspace Layout")
            emp = st.number_input("Personnel Capacity Profile (Headcount)", 15, 1200, value=250)
            prod = st.slider("Productive Assembly Output Target (Units)", 300.0, 25000.0, 9500.0, step=250.0)
            green = st.slider("Biophilic Envelope Property Cover (%)", 0.0, 45.0, 22.0, step=1.0)
            
        submit_btn = st.form_submit_button("Run Deep Learning Evaluation Model")
        
    if submit_btn:
        # Re-verify and isolate the carbon metric step calculation used inside the engine
        calc_carbon = (elec * 0.42 + fuel * 2.68 - solar * 0.36 - renew_pct * 9) / 100
        calc_carbon = max(calc_carbon, 5.0)
        
        feature_dict = {
            "Electricity_kWh": elec,
            "Water_Usage_L": water,
            "Fuel_Consumption_L": fuel,
            "Solar_Energy_kWh": solar,
            "Waste_Generated_kg": waste,
            "Recycling_Rate": recycling,
            "Employees": emp,
            "Production_Output": prod,
            "Green_Area_Percentage": green,
            "Renewable_Energy_Percentage": renew_pct,
            "Carbon_Emission": calc_carbon
        }
        
        # Map through Predictor Wrapper Class
        score = predictor.predict_from_dict(feature_dict)
        
        # Save state parameters securely inside local scope
        st.session_state.prediction = score
        st.session_state.raw_features = feature_dict
        st.session_state.recommendations = generate_recommendations(feature_dict)
        st.session_state.dashboard_data = dashboard_summary(score, calc_carbon)
        
        st.success("🎉 Deep neural network model pass completed. Navigate to the Dashboard or Report tabs to analyze results.")

# ------------------------------------------------------------
# VIEW 3: BATCH MATRIX PROCESSING NODE
# ------------------------------------------------------------
elif page == "📂 Batch Prediction":
    section_title("Bulk Asset Verification Engine")
    st.write("Upload structural corporate matrix files matching the 11 feature names layout below to run batch operations.")
    
    uploaded_file = st.file_uploader("Choose CSV File Input Profile", type=["csv"])
    if uploaded_file is not None:
        try:
            df_batch = pd.read_csv(uploaded_file)
            missing_cols = [c for c in FEATURE_COLUMNS if c not in df_batch.columns]
            
            if missing_cols:
                st.error(f"Missing configuration structure headers layout schema parameters: {missing_cols}")
            else:
                if st.button("Execute Model Processing Tracks"):
                    with st.spinner("Calculating neural evaluations across dataset profiles..."):
                        processed_df = predictor.predict_csv(uploaded_file)
                        st.session_state.uploaded_dataframe = processed_df
                        
                        st.write("### Model Predictions Preview", processed_df.head(10))
                        
                        # Generate export link node
                        output_stream = io.BytesIO()
                        processed_df.to_csv(output_stream, index=False)
                        st.download_button(
                            label="📥 Save Complete Annotated Evaluation Report (CSV)",
                            data=output_stream.getvalue(),
                            file_name="EcoVision_Batch_Inference_Report.csv",
                            mime="text/csv"
                        )
        except Exception as e:
            st.error(f"Error parsing batch dataset file: {e}")

# ------------------------------------------------------------
# VIEW 4: STATISTICAL INVENTORY EXPLORER
# ------------------------------------------------------------
elif page == "📈 Analytics":
    section_title("Historical Dataset Explorer Node")
    
    if not DATA_PATH.exists():
        st.info("Analytical data records matrix empty. Compile database via terminal pipeline profile routines first.")
    else:
        df_analysis = pd.read_csv(DATA_PATH)
        
        st.markdown("##### Global Dataset Dimensions Overview")
        st.dataframe(df_analysis.describe().T[['mean', 'std', 'min', 'max']], use_container_width=True)
        
        # Chart 1: Variable Distros
        st.markdown("---")
        target_col = st.selectbox("Select Target Analytics Parameter Focus Profile", df_analysis.columns.tolist(), index=11)
        fig_hist = px.histogram(df_analysis, x=target_col, title=f"Sample Profile Field Density Trajectory: {target_col}", color_discrete_sequence=["#16a34a"])
        st.plotly_chart(fig_hist, use_container_width=True)

# ------------------------------------------------------------
# VIEW 5: COMPLIANCE AUDITING NODE
# ------------------------------------------------------------
elif page == "📄 Report":
    section_title("Certified Compliance PDF Reporting Engine")
    
    if st.session_state.prediction is None:
        no_prediction()
    else:
        st.write("Generate and download a stylized PDF audit statement reflecting the current system data logs.")
        
        # Render current contextual advice
        st.markdown("##### Strategic Performance Suggestions")
        recommendation_cards(st.session_state.recommendations)
        
        st.markdown("---")
        # Compile ReportLab buffer
        pdf_file = build_pdf_document(
            st.session_state.raw_features,
            st.session_state.prediction,
            st.session_state.dashboard_data
        )
        
        st.download_button(
            label="📥 Export Institutional Certified Audit PDF Statement",
            data=pdf_file,
            file_name="EcoVision_Corporate_Sustainability_Report.pdf",
            mime="application/pdf"
        )