import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import gradio as gr
import plotly.express as px
from scipy.stats import linregress

sns.set_style("whitegrid")

# === Feature 1: Reliable Data Loading + Basic Cleaning Pipeline ===

def load_and_clean_data():
    """
    Loads the new Swiggy delivery dataset and performs essential cleaning.
    Returns a cleaned DataFrame ready for analysis.
    """
    try:
        # Update filename to match the uploaded file (note the space and parentheses)
        df = pd.read_csv("swiggy (1).csv")
        print(f"Raw data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    except FileNotFoundError:
        raise gr.Error("File 'swiggy (1).csv' not found. Please ensure the file is in the working directory.")
    
    # Drop the unnecessary unnamed index column
    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])
    
    # Drop rider_id (unique identifier, not useful for aggregated analysis)
    if 'rider_id' in df.columns:
        df = df.drop(columns=['rider_id'])
    
    # Handle missing values
    
    # Numerical columns - fill with median (robust to outliers)
    numerical_cols = ['age', 'ratings', 'multiple_deliveries', 'pickup_time_minutes', 'order_time_hour']
    for col in numerical_cols:
        if col in df.columns:
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)
    
    # Categorical columns - fill with 'Unknown'
    categorical_cols = ['weather', 'traffic', 'festival', 'city_type', 'order_time_of_day']
    for col in categorical_cols:
        if col in df.columns:
            df[col].fillna('Unknown', inplace=True)
    
    # Critical geospatial/distance columns - drop rows with any missing (about 8% of data)
    # These are essential for accurate analysis (e.g., distance calculations, maps later)
    critical_cols = ['restaurant_latitude', 'restaurant_longitude',
                     'delivery_latitude', 'delivery_longitude', 'distance', 'distance_type']
    before_drop = len(df)
    df.dropna(subset=critical_cols, inplace=True)
    after_drop = len(df)
    print(f"Dropped {before_drop - after_drop} rows with missing critical location/distance data "
          f"({(before_drop - after_drop)/before_drop:.1%} of total)")
    
    # Feature Engineering (adapted to new dataset)
    # Is_Late: delivery took more than 45 minutes (common industry threshold)
    df['Is_Late'] = (df['time_taken'] > 45).astype(int)
    
    # Convert order_date to datetime for future time-based analysis
    df['order_date'] = pd.to_datetime(df['order_date'])
    
    # Optional: Ensure correct data types
    df['vehicle_condition'] = df['vehicle_condition'].astype(int)
    df['multiple_deliveries'] = df['multiple_deliveries'].astype(int)
    df['is_weekend'] = df['is_weekend'].astype(bool)
    
    print(f"Cleaned data ready: {df.shape[0]} rows, {df.shape[1]} columns")
    return df

# Load and clean the data once at startup
df = load_and_clean_data()

# === Rest of the dashboard (updated to use new columns) ===

def analyze_swiggy():
    outputs = []

    # Overview
    outputs.append(gr.Markdown(f"### 📊 Swiggy Real Delivery Data Analysis ({len(df)} Orders)"))
    outputs.append(gr.Dataframe(df.head(10), label="Sample Orders"))

    # Key Statistics (updated for new relevant columns)
    outputs.append(gr.Markdown("### Key Statistics"))
    stats_summary = df[['time_taken', 'distance', 'ratings', 'age', 'multiple_deliveries']].agg(
        ['mean', 'median', 'std']).round(2)
    outputs.append(gr.Dataframe(stats_summary))

    # Late Delivery Analysis
    late_prob = df['Is_Late'].mean()
    city_late = df.groupby('city_name')['Is_Late'].mean().sort_values(ascending=False)
    outputs.append(gr.Markdown(f"**Overall Late Delivery Probability: {late_prob:.1%}**"))
    outputs.append(gr.Dataframe(city_late.reset_index().rename(columns={'Is_Late': 'Late Probability'})))

    # Correlation: Distance vs Time Taken (more meaningful now)
    corr_result = linregress(df['distance'], df['time_taken'])
    corr = corr_result.rvalue
    outputs.append(gr.Markdown(f"**Correlation (Distance vs Time Taken): {corr:.2f}**"))

    # Plot 1: Distribution of Delivery Time
    fig1, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(df['time_taken'], kde=True, bins=20, color='skyblue', ax=ax)
    ax.set_title('Distribution of Delivery Time (Minutes)')
    ax.axvline(45, color='red', linestyle='--', label='Late Threshold (45 min)')
    ax.legend()
    outputs.append(gr.Plot(fig1))

    # Plot 2: Late Probability by City
    fig2 = px.bar(city_late.reset_index(), x='city_name', y='Is_Late',
                  title='Late Delivery Probability by City',
                  labels={'Is_Late': 'Probability', 'city_name': 'City'},
                  color='Is_Late', color_continuous_scale='Reds')
    outputs.append(gr.Plot(fig2))

    # Plot 3: Time Taken vs Distance Scatter
    fig3 = px.scatter(df.sample(5000), x='distance', y='time_taken',  # Sample for performance
                      color='traffic', hover_data=['weather', 'city_name'],
                      title=f'Delivery Time vs Distance (R = {corr:.2f})')
    fig3.add_hline(y=45, line_dash="dash", line_color="red", annotation_text="Late Threshold")
    outputs.append(gr.Plot(fig3))

    # Additional Insights
    outputs.append(gr.Markdown("### Additional Insights"))

    # Delivery Time by Weather
    fig4 = px.box(df, x='weather', y='time_taken', color='weather',
                  title='Delivery Time Distribution by Weather')
    outputs.append(gr.Plot(fig4))

    # Order Type Popularity
    order_count = df['type_of_order'].value_counts()
    fig5 = px.pie(values=order_count.values, names=order_count.index,
                  title='Order Type Share')
    outputs.append(gr.Plot(fig5))

    # Multiple Deliveries Impact
    fig6 = px.violin(df, x='multiple_deliveries', y='time_taken', color='multiple_deliveries',
                     title='Impact of Multiple Deliveries on Time Taken',
                     labels={'multiple_deliveries': 'Multiple Deliveries (0=No, 1+=Yes)'})
    outputs.append(gr.Plot(fig6))

    return outputs


# === Gradio Dashboard ===
with gr.Blocks(title="Swiggy Delivery Analysis") as demo:
    gr.Markdown("# 🍛 Swiggy Real Delivery Analysis Dashboard")
    gr.Markdown("Exploratory analysis on real-world food delivery data (45k+ orders) with late delivery insights")

    with gr.Column():
        btn = gr.Button("🚀 Run Full Analysis", variant="primary", size="lg")
        outputs_list = [
            gr.Markdown(), gr.Dataframe(),
            gr.Markdown(), gr.Dataframe(),
            gr.Markdown(), gr.Dataframe(),
            gr.Markdown(),
            gr.Plot(), gr.Plot(), gr.Plot(),
            gr.Markdown(),
            gr.Plot(), gr.Plot(), gr.Plot()
        ]
        btn.click(fn=analyze_swiggy, outputs=outputs_list)

demo.launch()
