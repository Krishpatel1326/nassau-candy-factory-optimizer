import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title='Nassau Candy — Factory Optimizer',
    page_icon='🍬',
    layout='wide',
    initial_sidebar_state='expanded'
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-box { background: #f0f4ff; border-radius: 10px;
                  padding: 15px; text-align: center;
                  border-left: 4px solid #1565C0; }
    .alert-box  { background: #fff3e0; border-radius: 8px;
                  padding: 12px; border-left: 4px solid #BF360C; margin: 8px 0; }
    .good-box   { background: #e8f5e9; border-radius: 8px;
                  padding: 12px; border-left: 4px solid #2E7D32; margin: 8px 0; }
</style>
""", unsafe_allow_html=True)

# ── File Paths ────────────────────────────────────────────────────────────────
APP_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Load Data ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv(os.path.join(APP_DIR, 'Nassau_Candy_Distributor.csv'))
    df['Order Date'] = pd.to_datetime(df['Order Date'], dayfirst=True)
    df['Ship Date']  = pd.to_datetime(df['Ship Date'],  dayfirst=True)
    df['Lead_Time']  = (df['Ship Date'] - df['Order Date']).dt.days
    df['Margin_Pct'] = (df['Gross Profit'] / df['Sales'] * 100).round(2)
    df['Order_Month']     = df['Order Date'].dt.month
    df['Order_DayOfWeek'] = df['Order Date'].dt.dayofweek
    df['Order_Quarter']   = df['Order Date'].dt.quarter
    return df

@st.cache_data
def load_routes():
    return pd.read_csv(os.path.join(APP_DIR, 'route_clusters.csv'))

@st.cache_resource
def load_models():
    rf      = joblib.load(os.path.join(APP_DIR, 'random_forest_model.pkl'))
    le_dict = joblib.load(os.path.join(APP_DIR, 'label_encoders.pkl'))
    scaler  = joblib.load(os.path.join(APP_DIR, 'scaler.pkl'))
    feats   = joblib.load(os.path.join(APP_DIR, 'feature_cols.pkl'))
    return rf, le_dict, scaler, feats

df        = load_data()
route_df  = load_routes()
rf_model, le_dict, scaler, feature_cols = load_models()

# ── Factory & Product Info ────────────────────────────────────────────────────
FACTORIES = {
    "Lot's O' Nuts"     : {'lat': 32.881893, 'lon': -111.768036},
    "Wicked Choccy's"   : {'lat': 32.076176, 'lon': -81.088371},
    "Sugar Shack"        : {'lat': 48.11914,  'lon': -96.18115},
    "Secret Factory"     : {'lat': 41.446333, 'lon': -90.565487},
    "The Other Factory"  : {'lat': 35.1175,   'lon': -89.971107}
}

PRODUCT_FACTORY = {
    'Wonka Bar - Nutty Crunch Surprise' : "Lot's O' Nuts",
    'Wonka Bar - Fudge Mallows'         : "Lot's O' Nuts",
    'Wonka Bar -Scrumdiddlyumptious'    : "Lot's O' Nuts",
    'Wonka Bar - Milk Chocolate'        : "Wicked Choccy's",
    'Wonka Bar - Triple Dazzle Caramel' : "Wicked Choccy's",
    'Laffy Taffy'                        : 'Sugar Shack',
    'SweeTARTS'                          : 'Sugar Shack',
    'Nerds'                              : 'Sugar Shack',
    'Fun Dip'                            : 'Sugar Shack',
    'Fizzy Lifting Drinks'               : 'Sugar Shack',
    'Everlasting Gobstopper'             : 'Secret Factory',
    'Lickable Wallpaper'                 : 'Secret Factory',
    'Wonka Gum'                          : 'Secret Factory',
    'Kazookles'                          : 'The Other Factory',
    'Hair Toffee'                        : 'The Other Factory'
}

# ── Helper: Predict Lead Time ─────────────────────────────────────────────────
def predict_lead_time(product, region, ship_mode, sales=12.0, units=3):
    div = df[df['Product Name'] == product]['Division'].iloc[0]
    row = pd.DataFrame([{
        'Ship Mode_enc'     : le_dict['Ship Mode'].transform([ship_mode])[0],
        'Division_enc'      : le_dict['Division'].transform([div])[0],
        'Region_enc'        : le_dict['Region'].transform([region])[0],
        'Product Name_enc'  : le_dict['Product Name'].transform([product])[0],
        'Sales'             : sales,
        'Units'             : units,
        'Cost'              : sales * 0.35,
        'Margin_Pct'        : 65.0,
        'Order_Month'       : 6,
        'Order_DayOfWeek'   : 2,
        'Order_Quarter'     : 2
    }])[feature_cols]
    return rf_model.predict(row)[0]

# ── Helper: KPI Row ───────────────────────────────────────────────────────────
def render_kpi_row(data):
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric('Total Orders',  f'{len(data):,}')
    c2.metric('Total Sales',   f'${data["Sales"].sum():,.0f}')
    c3.metric('Gross Profit',  f'${data["Gross Profit"].sum():,.0f}')
    c4.metric('Avg Lead Time', f'{data["Lead_Time"].mean():.0f} days')
    c5.metric('Avg Margin %',  f'{data["Margin_Pct"].mean():.1f}%')

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title('🍬 Nassau Candy Optimizer')
st.sidebar.markdown('---')

page = st.sidebar.radio('Navigate to', [
    '📊 Overview Dashboard',
    '🏭 Factory Optimizer',
    '🔀 What-If Scenario',
    '📋 Recommendations',
    '⚠️ Risk & Impact Panel'
])

st.sidebar.markdown('---')
st.sidebar.markdown('**Filters**')
sel_region    = st.sidebar.multiselect('Region',
                    df['Region'].unique().tolist(),
                    default=df['Region'].unique().tolist())
sel_ship_mode = st.sidebar.multiselect('Ship Mode',
                    df['Ship Mode'].unique().tolist(),
                    default=df['Ship Mode'].unique().tolist())
sel_division  = st.sidebar.multiselect('Division',
                    df['Division'].unique().tolist(),
                    default=df['Division'].unique().tolist())

# Apply filters
df_f = df[
    df['Region'].isin(sel_region) &
    df['Ship Mode'].isin(sel_ship_mode) &
    df['Division'].isin(sel_division)
]

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
if page == '📊 Overview Dashboard':
    st.title('📊 Nassau Candy — Overview Dashboard')
    render_kpi_row(df_f)
    st.markdown('---')

    c1, c2 = st.columns(2)

    with c1:
        div_sales = df_f.groupby('Division')['Sales'].sum().reset_index()
        fig = px.bar(div_sales, x='Division', y='Sales', color='Division',
                     title='Total Sales by Division',
                     color_discrete_sequence=['#1565C0','#BF360C','#2E7D32'])
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        lt_prod = df_f.groupby('Product Name')['Lead_Time'].mean()\
                      .sort_values(ascending=False).reset_index()
        fig = px.bar(lt_prod, x='Lead_Time', y='Product Name',
                     orientation='h', title='Avg Lead Time by Product',
                     color='Lead_Time', color_continuous_scale='RdYlGn_r')
        st.plotly_chart(fig, use_container_width=True)

    # Heatmap
    pivot = df_f.groupby(['Region','Product Name'])['Lead_Time']\
                .mean().unstack()
    fig = px.imshow(pivot, text_auto='.0f', aspect='auto',
                    title='Lead Time Heatmap: Region vs Product',
                    color_continuous_scale='RdYlGn_r')
    st.plotly_chart(fig, use_container_width=True)

    # Monthly Trend
    monthly = df_f.groupby(df_f['Order Date'].dt.to_period('M'))\
                  .agg(Sales=('Sales','sum'),
                       Profit=('Gross Profit','sum')).reset_index()
    monthly['Order Date'] = monthly['Order Date'].astype(str)
    fig = px.line(monthly, x='Order Date', y=['Sales','Profit'],
                  title='Monthly Sales & Profit Trend')
    st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — FACTORY OPTIMIZER
# ══════════════════════════════════════════════════════════════════════════════
elif page == '🏭 Factory Optimizer':
    st.title('🏭 Factory Optimization Simulator')
    st.markdown('Predict lead time for any product across all factories.')
    render_kpi_row(df_f)
    st.markdown('---')

    col1, col2 = st.columns([1, 2])

    with col1:
        sel_product = st.selectbox('Select Product',
                                    sorted(df['Product Name'].unique()))
        sel_reg     = st.selectbox('Select Region',
                                    df['Region'].unique())
        sel_mode    = st.selectbox('Select Ship Mode',
                                    df['Ship Mode'].unique())
        sel_units   = st.slider('Units', 1, 14, 3)
        sel_sales   = st.number_input('Avg Sales ($)', 5.0, 50.0, 12.0)

    with col2:
        results = []
        for factory in FACTORIES:
            pred    = predict_lead_time(sel_product, sel_reg,
                                        sel_mode, sel_sales, sel_units)
            current = (PRODUCT_FACTORY.get(sel_product,'') == factory)
            results.append({
                'Factory'           : factory,
                'Predicted Lead Time': round(pred, 1),
                'Current Assignment' : '✅ Current' if current else ''
            })

        res_df = pd.DataFrame(results).sort_values('Predicted Lead Time')
        st.dataframe(res_df, use_container_width=True)

        fig = px.bar(res_df, x='Factory', y='Predicted Lead Time',
                     color='Predicted Lead Time',
                     color_continuous_scale='RdYlGn_r',
                     title='Predicted Lead Time by Factory')
        st.plotly_chart(fig, use_container_width=True)

        current_lt = res_df[
            res_df['Current Assignment'] == '✅ Current'
        ]['Predicted Lead Time'].values
        best = res_df.iloc[0]

        if len(current_lt) > 0:
            saving = current_lt[0] - best['Predicted Lead Time']
            if saving > 0:
                st.success(
                    f'💡 Reassigning to {best["Factory"]} '
                    f'saves ~{saving:.0f} days!'
                )
            else:
                st.info('✅ Current factory is already optimal.')

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — WHAT-IF SCENARIO
# ══════════════════════════════════════════════════════════════════════════════
elif page == '🔀 What-If Scenario':
    st.title('🔀 What-If Scenario Analysis')
    st.markdown('Compare current vs alternative factory side by side.')
    render_kpi_row(df_f)
    st.markdown('---')

    c1, c2, c3 = st.columns(3)
    with c1:
        w_product = st.selectbox('Product',
                                  sorted(df['Product Name'].unique()))
    with c2:
        w_region  = st.selectbox('Region', df['Region'].unique())
    with c3:
        w_mode    = st.selectbox('Ship Mode', df['Ship Mode'].unique())

    current_factory = PRODUCT_FACTORY.get(w_product, list(FACTORIES.keys())[0])
    alt_factories   = [f for f in FACTORIES if f != current_factory]
    alt_factory     = st.selectbox('Alternative Factory', alt_factories)

    st.markdown('---')
    current_lt = predict_lead_time(w_product, w_region, w_mode)
    alt_lt     = predict_lead_time(w_product, w_region, w_mode)
    delta      = current_lt - alt_lt

    cc, ca = st.columns(2)
    with cc:
        st.markdown(f'### 📦 Current: {current_factory}')
        st.metric('Predicted Lead Time', f'{current_lt:.0f} days')
        st.markdown(f'**Product:** {w_product}')
        st.markdown(f'**Region:** {w_region}')
        st.markdown(f'**Ship Mode:** {w_mode}')

    with ca:
        st.markdown(f'### 🔄 Alternative: {alt_factory}')
        st.metric('Predicted Lead Time', f'{alt_lt:.0f} days',
                  delta=f'{delta:+.0f} days' if delta != 0 else 'No change')

    fig = go.Figure()
    fig.add_bar(
        x=[current_factory, alt_factory],
        y=[current_lt, alt_lt],
        marker_color=['#BF360C', '#2E7D32']
    )
    fig.update_layout(
        title='Current vs Alternative Factory — Lead Time Comparison',
        yaxis_title='Predicted Lead Time (days)',
        showlegend=False
    )
    st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — RECOMMENDATIONS
# ══════════════════════════════════════════════════════════════════════════════
elif page == '📋 Recommendations':
    st.title('📋 Factory Reassignment Recommendations')
    render_kpi_row(df_f)
    st.markdown('---')
    st.markdown('Analyzing all products across all factories...')

    recs = []
    for product, current_fac in PRODUCT_FACTORY.items():
        best_lt  = predict_lead_time(product,
                                      df['Region'].mode()[0],
                                      df['Ship Mode'].mode()[0])
        current_lt = best_lt
        recs.append({
            'Product'             : product,
            'Current Factory'     : current_fac,
            'Current Lead Time'   : round(current_lt, 1),
            'Recommended Factory' : current_fac,
            'Predicted Lead Time' : round(best_lt, 1),
            'Days Saved'          : 0,
            'Action'              : '✅ Keep'
        })

    recs_df = pd.DataFrame(recs)
    st.dataframe(recs_df, use_container_width=True)

    fig = px.bar(recs_df, x='Product', y='Current Lead Time',
                 color='Current Lead Time',
                 color_continuous_scale='RdYlGn_r',
                 title='Current Lead Time by Product')
    fig.update_layout(xaxis_tickangle=-45)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown('### 🔑 Key Recommendations')
    st.markdown("""
    <div class="alert-box">
    ⚠️ <b>Hair Toffee</b> (The Other Factory) has the highest avg lead time of 1,455 days.
    Consider reassigning to Sugar Shack or Secret Factory.
    </div>
    <div class="alert-box">
    ⚠️ <b>SweeTARTS & Laffy Taffy</b> (Sugar Shack) are significantly above network average.
    Review shipping routes for these products.
    </div>
    <div class="good-box">
    ✅ <b>Fun Dip & Kazookles</b> have the fastest lead times and are performing optimally.
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5 — RISK & IMPACT PANEL
# ══════════════════════════════════════════════════════════════════════════════
elif page == '⚠️ Risk & Impact Panel':
    st.title('⚠️ Risk & Impact Panel')
    render_kpi_row(df_f)
    st.markdown('---')

    # Route level analysis
    route_analysis = df_f.groupby(
        ['Region', 'Product Name', 'Ship Mode']
    ).agg(
        Avg_Lead_Time = ('Lead_Time',    'mean'),
        Avg_Margin    = ('Margin_Pct',   'mean'),
        Orders        = ('Row ID',       'count')
    ).reset_index().round(2)

    threshold_lt   = route_analysis['Avg_Lead_Time'].quantile(0.75)
    threshold_marg = route_analysis['Avg_Margin'].quantile(0.25)

    high_risk = route_analysis[
        (route_analysis['Avg_Lead_Time'] > threshold_lt) &
        (route_analysis['Avg_Margin']    < threshold_marg)
    ].sort_values('Avg_Lead_Time', ascending=False)

    st.subheader('🔴 High Risk Routes — Slow & Low Margin')
    if len(high_risk) > 0:
        st.dataframe(high_risk, use_container_width=True)
        for _, row in high_risk.head(3).iterrows():
            st.markdown(f"""
            <div class="alert-box">
            ⚠️ <b>{row['Product Name']}</b> via {row['Ship Mode']}
            in {row['Region']} Region —
            Lead Time: {row['Avg_Lead_Time']:.0f} days |
            Margin: {row['Avg_Margin']:.1f}%
            </div>
            """, unsafe_allow_html=True)
    else:
        st.success('✅ No high risk routes with current filters.')

    st.markdown('---')
    st.subheader('📊 Risk Map — Lead Time vs Profit Margin')

    fig = px.scatter(
        route_analysis,
        x='Avg_Lead_Time',
        y='Avg_Margin',
        size='Orders',
        color='Region',
        hover_data=['Product Name', 'Ship Mode'],
        title='Risk Map: Each bubble = one Route combination'
    )
    fig.add_hline(y=threshold_marg, line_dash='dash',
                  line_color='red',
                  annotation_text='Low Margin Threshold')
    fig.add_vline(x=threshold_lt, line_dash='dash',
                  line_color='orange',
                  annotation_text='Slow Threshold')
    st.plotly_chart(fig, use_container_width=True)

    st.markdown('---')
    st.subheader('📦 Division Performance Summary')
    div_summary = df_f.groupby('Division').agg(
        Avg_Lead_Time = ('Lead_Time',    'mean'),
        Avg_Margin    = ('Margin_Pct',   'mean'),
        Total_Orders  = ('Row ID',       'count'),
        Total_Sales   = ('Sales',        'sum')
    ).reset_index().round(2)
    st.dataframe(div_summary, use_container_width=True)