import streamlit as st
import pandas as pd
import plotly.express as px
import requests

# --- Your Existing Code (Unchanged) ---

st.set_page_config(layout="wide", page_title="India's Popular Flowers")

data = {
    'Flower': ['Marigold (Genda)', 'Rose (Gulab)', 'Jasmine (Mogra)', 'Chrysanthemum', 'Tuberose (Rajnigandha)', 'Others'],
    'Count': [450, 300, 150, 75, 50, 75],
    'Cultural Significance': ['Festivals, Garlands', 'Gifting, Decoration', 'Perfume, Hair', 'Worship, Decoration', 'Worship, Fragrance', 'Various']
}
df = pd.DataFrame(data)

st.title("🌺 India's Most Popular Flowers Dashboard")

col1, col2 = st.columns(2)

with col1:
    st.header("Overview & Source Data")
    st.markdown("""
    This dashboard visualizes the hypothetical popularity (based on cultivation and cultural usage) of flowers in India.
    
    The pie chart on the right displays the proportional breakdown of these popular varieties.
    """)

    st.subheader("Underlying Data Table")
    st.dataframe(df, use_container_width=True)

    st.markdown("""
    **💡 How to Update the Chart:**
    To change the pie chart, simply edit the **'Count'** column values in the Python script above, then save the file.
    The chart will automatically update to reflect the new proportions.
    """)

with col2:
    st.header("Popularity Distribution")

    fig = px.pie(
        df,
        values='Count',
        names='Flower',
        title='Proportional Popularity of Flowers (Hypothetical Data)',
        hole=0.4,
        color_discrete_sequence=px.colors.sequential.RdBu
    )
    
    fig.update_traces(textposition='inside', textinfo='percent+label', marker=dict(line=dict(color='#000000', width=1)))
    fig.update_layout(showlegend=True, margin=dict(t=50, b=0, l=0, r=0))

    st.plotly_chart(fig, use_container_width=True)

st.markdown("---")
st.caption("Data is hypothetical and based on commonly cultivated and used flowers in India.")

# ----------------------------------------------------
# 🚀 NEW FEATURES (ADDED BELOW — NOTHING ABOVE CHANGED)
# ----------------------------------------------------

st.header("🌼 Choose Your Favourite Flower")

# Step 1 — user input
user_flower = st.text_input("Enter your favourite flower:")

# Hypothetical global popularity dataset
global_popularity = {
    "rose": 38,
    "lily": 12,
    "tulip": 10,
    "sunflower": 8,
    "orchid": 7,
    "marigold": 6,
    "jasmine": 5,
    "lotus": 4,
    "hibiscus": 3,
    "other": 7
}

# When user enters a flower
if user_flower:
    flower_key = user_flower.lower()

    # Step 2 — Find popularity
    popularity = global_popularity.get(flower_key, None)

    if popularity:
        st.success(f"🌍 **{user_flower.title()}** is approximately **{popularity}%** globally popular.")

        # Create a pie chart showing only this flower vs the rest of world
        df_global = pd.DataFrame({
            "Category": [user_flower.title(), "Other Flowers"],
            "Percentage": [popularity, 100 - popularity]
        })

        st.subheader("🌎 Global Popularity Pie Chart")

        fig2 = px.pie(
            df_global,
            names="Category",
            values="Percentage",
            hole=0.3,
            title=f"Global Popularity Share of {user_flower.title()}"
        )

        st.plotly_chart(fig2, use_container_width=True)

    else:
        st.warning(f"Flower not found in global dataset — marking it under **Other Flowers**.")
    
    # ----------------------------------------------------
    # 🖼️ Step 3 — Show flower images WITHOUT API
    # ----------------------------------------------------
    st.subheader(f"📸 {user_flower.title()} Images")

    flower_images = {
        "rose": [
            "https://upload.wikimedia.org/wikipedia/commons/2/24/Red_rose.jpg",
            "https://upload.wikimedia.org/wikipedia/commons/b/bf/Red_rose_with_thorns.jpg"
        ],
        "sunflower": [
            "https://upload.wikimedia.org/wikipedia/commons/4/40/Sunflower_sky_backdrop.jpg",
            "https://upload.wikimedia.org/wikipedia/commons/1/15/Field_of_sunflowers.jpg"
        ],
        "marigold": [
            "https://upload.wikimedia.org/wikipedia/commons/2/2a/Marigold_flowers_in_Kolkata_India.jpg"
        ],
        "jasmine": [
            "https://upload.wikimedia.org/wikipedia/commons/0/09/Jasminum_sambac_04.jpg"
        ],
        "tulip": [
            "https://upload.wikimedia.org/wikipedia/commons/4/45/Pink_tulip_-_floriade_canberra.jpg"
        ],
        "orchid": [
            "https://upload.wikimedia.org/wikipedia/commons/8/8c/Phalaenopsis_JPEG.png"
        ],
        "lotus": [
            "https://upload.wikimedia.org/wikipedia/commons/0/05/Indian_Lotus.jpg"
        ]
    }

    flower_key = user_flower.lower()

    if flower_key in flower_images:
        imgs = flower_images[flower_key]
        img_cols = st.columns(len(imgs))

        for i, url in enumerate(imgs):
            img_cols[i].image(url, use_container_width=True)

    else:
        st.warning("No free images available for this flower yet.")
