import streamlit as st
import pandas as pd
import plotly.express as px
from observability.analytics import get_all_logs_df, get_kpis

st.set_page_config(page_title="AI Store - Admin Dashboard", page_icon="📊", layout="wide")

st.title("📊 AI Laptop Store - Evaluation Dashboard")
st.markdown("Monitor GenAI performance, retrieve metrics, and hallucination rates.")

kpis = get_kpis()
df = get_all_logs_df()

# --- KPIs ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Queries", kpis["total_queries"])
col2.metric("Failed Queries", kpis["failed_queries"])
col3.metric("Avg Latency (ms)", f"{kpis['avg_latency']:.0f}")
col4.metric("Hallucination Rate", f"{kpis['hallucination_rate']:.1f}%")

st.markdown("---")

tab1, tab2, tab3 = st.tabs(["📈 Overview", "📝 Query Logs", "⚠️ Failure Analysis"])

with tab1:
    st.subheader("Performance Metrics")
    if not df.empty and 'faithfulness' in df:
        metric_cols = st.columns(2)
        with metric_cols[0]:
            st.metric("Avg Faithfulness", f"{kpis['avg_faithfulness']:.2f}")
        with metric_cols[1]:
            st.metric("Avg Answer Relevancy", f"{kpis['avg_relevancy']:.2f}")
            
        st.subheader("Latency Trend")
        if 'timestamp' in df and not df.empty:
            fig = px.line(df, x='timestamp', y='latency_ms', title='Latency over time')
            st.plotly_chart(fig, width='stretch')
    else:
        st.info("No evaluation data available yet. Run evaluate.py to populate metrics.")

with tab2:
    st.subheader("Recent Queries")
    if not df.empty:
        display_df = df[['timestamp', 'user_question', 'response', 'latency_ms', 'failed_query']].sort_values(by='timestamp', ascending=False)
        st.dataframe(display_df, width='stretch')
    else:
        st.info("No interaction logs found.")

with tab3:
    st.subheader("Failure Analysis")
    if not df.empty:
        failures = df[df['failed_query'] == True]
        if not failures.empty:
            st.warning(f"Found {len(failures)} failed queries.")
            st.dataframe(failures[['timestamp', 'user_question', 'response']], width='stretch')
        else:
            st.success("No failed queries logged!")
            
        if 'faithfulness' in df:
            hallucinations = df[df['faithfulness'] < 0.8]
            if not hallucinations.empty:
                st.error(f"Found {len(hallucinations)} queries with potential hallucination (Faithfulness < 0.8)")
                st.dataframe(hallucinations[['user_question', 'response', 'faithfulness']], width='stretch')
