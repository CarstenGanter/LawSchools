import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np

# Set Page Config
st.set_page_config(layout="wide", page_title="Law School Analytics", page_icon="⚖️")

# Custom CSS
st.markdown("""
<style>
    .main {
        /* background-color: #f5f5f5; */
    }
    h1, h2, h3 {
        /* color: #2c3e50; */
    }
</style>
""", unsafe_allow_html=True)

# Load Data
@st.cache_data
def load_data():
    df = pd.read_csv('lawschool_cleaned.csv')
    return df

df = load_data()

# Sidebar
st.sidebar.title("⚖️ Law School Explorer")
st.sidebar.image("https://img.icons8.com/color/96/000000/law.png", width=100)

# Filters
st.sidebar.subheader("Filters")
rank_range = st.sidebar.slider("Rank Range", 1, 200, (1, 50))
tuition_range = st.sidebar.slider("Tuition Range", 0, 80000, (0, 80000))
selected_states = st.sidebar.multiselect("State", df['Location'].apply(lambda x: x.split(',')[-1].strip() if isinstance(x, str) else 'Unknown').unique())

# Apply Filters
filtered_df = df[
    (df['Rank_Int'] >= rank_range[0]) & 
    (df['Rank_Int'] <= rank_range[1]) &
    (df['Tuition'] >= tuition_range[0]) &
    (df['Tuition'] <= tuition_range[1])
]

if selected_states:
    filtered_df = filtered_df[filtered_df['Location'].apply(lambda x: x.split(',')[-1].strip() if isinstance(x, str) else 'Unknown').isin(selected_states)]

# Main Content
st.title("🎓 Law School Analytics Dashboard")
st.markdown("Explore data, compare schools, and predict outcomes.")

# Tabs
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["Overview", "Financials", "Academics", "Employment", "Comparison", "Predictor"])

with tab1:
    st.header("Market Overview")
    
    # Metrics
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Schools Tracked", len(filtered_df))
    c2.metric("Avg Acceptance Rate", f"{filtered_df['Acceptance Rate'].mean():.1%}")
    c3.metric("Avg Bar Pass Rate", f"{filtered_df['Bar Pass Rate'].mean():.1%}")
    c4.metric("Avg Median Salary", f"${filtered_df['Median Salary'].mean():,.0f}")
    
    # Scatter: Rank vs Salary
    st.subheader("Rank vs. Median Salary")
    fig_scatter = px.scatter(
        filtered_df, 
        x='Rank_Int', 
        y='Median Salary', 
        hover_name='School',
        hover_data=['Tuition', 'Bar Pass Rate'],
        color='Bar Pass Rate',
        size='Tuition',
        color_continuous_scale='Viridis',
        title="Impact of Rank on Salary (Size = Tuition)"
    )
    fig_scatter.update_layout(xaxis_autorange="reversed") # Rank 1 is best
    st.plotly_chart(fig_scatter, use_container_width=True)
    
    # Data Table
    st.subheader("Detailed Data")
    st.dataframe(filtered_df[['Rank', 'School', 'Location', 'Acceptance Rate', 'Bar Pass Rate', 'Median Salary', 'Tuition']])

with tab2:
    st.header("💰 Financial Analysis")
    
    # ROI Chart
    st.subheader("Tuition vs. Salary (ROI Proxy)")
    fig_roi = px.scatter(
        filtered_df,
        x='Tuition',
        y='Median Salary',
        hover_name='School',
        color='Rank_Int',
        title="Tuition vs. Expected Salary"
    )
    st.plotly_chart(fig_roi, use_container_width=True)
    
    # Debt Payback Calculator
    st.subheader("💸 Debt Payback Calculator")
    
    use_tuition = st.checkbox("Estimate Loan based on 3 Years of Tuition", value=True)
    
    col1, col2 = st.columns(2)
    with col1:
        if use_tuition:
            st.info("Loan amount calculated per school (Tuition × 3).")
        else:
            loan_amount = st.number_input("Total Loan Amount ($)", value=150000)
            
        interest_rate = st.slider("Interest Rate (%)", 1.0, 10.0, 6.5)
    with col2:
        years = st.slider("Repayment Term (Years)", 5, 25, 10)
        
    # Calculation Function
    def calculate_monthly_payment(loan, rate, years):
        r = rate / 100 / 12
        n = years * 12
        if r == 0: return loan / n
        return loan * (r * (1 + r)**n) / ((1 + r)**n - 1)

    # Apply to DataFrame
    calc_df = filtered_df.copy()
    
    if use_tuition:
        calc_df['Loan_Amount'] = calc_df['Tuition'] * 3
    else:
        calc_df['Loan_Amount'] = loan_amount
        
    calc_df['Monthly_Payment'] = calc_df['Loan_Amount'].apply(lambda x: calculate_monthly_payment(x, interest_rate, years))
    calc_df['Monthly_Gross'] = calc_df['Median Salary'] / 12
    calc_df['Monthly_Tax'] = calc_df['Monthly_Gross'] * 0.30 # Est 30% tax
    calc_df['Monthly_Disposable'] = calc_df['Monthly_Gross'] - calc_df['Monthly_Tax'] - calc_df['Monthly_Payment']
    
    # Sort by Disposable Income
    top_financial_df = calc_df.sort_values('Monthly_Disposable', ascending=False).head(15)
    
    # Stacked Bar Chart
    fig_debt = go.Figure()
    
    fig_debt.add_trace(go.Bar(
        x=top_financial_df['School'],
        y=top_financial_df['Monthly_Payment'],
        name='Loan Payment',
        marker_color='#e74c3c'
    ))
    
    fig_debt.add_trace(go.Bar(
        x=top_financial_df['School'],
        y=top_financial_df['Monthly_Tax'],
        name='Est. Taxes (30%)',
        marker_color='#95a5a6'
    ))
    
    fig_debt.add_trace(go.Bar(
        x=top_financial_df['School'],
        y=top_financial_df['Monthly_Disposable'],
        name='Disposable Income',
        marker_color='#2ecc71'
    ))
    
    fig_debt.update_layout(
        barmode='stack',
        title="Monthly Financial Breakdown (Top 15 Schools by Disposable Income)",
        xaxis_tickangle=-45,
        yaxis_title="Monthly USD ($)",
        legend_title="Breakdown",
        height=500
    )
    
    st.plotly_chart(fig_debt, use_container_width=True)
    
    if use_tuition:
        st.caption("Note: Loan amount is estimated as 3x annual tuition. Does not include living expenses or interest accumulation during school.")

with tab3:
    st.header("📚 Academic Outcomes")
    
    # Bar Pass Rate Distribution
    st.subheader("Bar Passage Rates Distribution")
    fig_hist = px.histogram(filtered_df, x='Bar Pass Rate', nbins=20, title="Distribution of Bar Pass Rates")
    st.plotly_chart(fig_hist, use_container_width=True)
    
    # LSAT vs GPA
    st.subheader("Admissions Landscape: LSAT vs GPA")
    fig_acad = px.scatter(
        filtered_df,
        x='L50',
        y='G50',
        color='Acceptance Rate',
        hover_name='School',
        title="Median LSAT vs Median GPA"
    )
    st.plotly_chart(fig_acad, use_container_width=True)

with tab4:
    st.header("💼 Employment Outcomes")
    
    # Salary Distribution
    st.subheader("Salary Distribution by Rank Tier")
    
    def get_tier(rank):
        if rank <= 14: return "T14"
        if rank <= 50: return "Tier 1"
        if rank <= 100: return "Tier 2"
        return "Tier 3/4"
        
    filtered_df['Tier'] = filtered_df['Rank_Int'].apply(get_tier)
    
    fig_box = px.box(filtered_df, x='Tier', y='Median Salary', color='Tier', 
                     category_orders={"Tier": ["T14", "Tier 1", "Tier 2", "Tier 3/4"]})
    st.plotly_chart(fig_box, use_container_width=True)

with tab5:
    st.header("⚔️ School Comparison")
    
    schools_to_compare = st.multiselect("Select Schools to Compare", df['School'].unique(), default=df['School'].head(3).tolist())
    
    if schools_to_compare:
        comp_df = df[df['School'].isin(schools_to_compare)].set_index('School')
        
        # Radar Chart
        categories = ['Acceptance Rate', 'Bar Pass Rate', 'Yield']
        # Normalize for radar
        # Invert Acceptance Rate (Lower is better)
        
        st.dataframe(comp_df[['Rank', 'Location', 'Tuition', 'Median Salary', 'L50', 'G50', 'Bar Pass Rate']])
        
        # Visual Comparison
        st.subheader("Metric Comparison")
        st.bar_chart(comp_df[['Median Salary', 'Tuition']])

with tab6:
    st.header("🔮 Admissions & Career Predictor")
    
    c1, c2 = st.columns(2)
    user_lsat = c1.number_input("Your LSAT Score", 120, 180, 165)
    user_gpa = c2.number_input("Your GPA", 2.0, 4.3, 3.7)
    
    st.subheader("Your Matches")
    
    # Simple Distance Logic
    # Calculate "Distance" = abs(LSAT - L50) + abs(GPA - G50)*10
    # Filter for schools where user is within range
    
    df['Distance'] = abs(df['L50'] - user_lsat) + abs(df['G50'] - user_gpa)*20
    
    # Reach, Target, Safety
    # Reach: User < School Medians
    # Target: User ~ School Medians
    # Safety: User > School Medians
    
    def classify_match(row):
        lsat_diff = user_lsat - row['L50']
        gpa_diff = user_gpa - row['G50']
        
        score = lsat_diff + gpa_diff * 10
        
        if score < -3: return "Reach"
        if score > 5: return "Safety"
        return "Target"
    
    df['Match_Type'] = df.apply(classify_match, axis=1)
    
    matches = df[df['Match_Type'].isin(['Reach', 'Target', 'Safety'])].sort_values('Distance').head(10)
    
    st.dataframe(matches[['School', 'Match_Type', 'Rank', 'L50', 'G50', 'Median Salary']].style.applymap(
        lambda x: "background-color: #ffcccc; color: black" if x == 'Reach' else ("background-color: #ccffcc; color: black" if x == 'Safety' else "background-color: #ffffcc; color: black"),
        subset=['Match_Type']
    ))
    
    st.caption("Note: This is a simplified prediction model based on median scores.")

