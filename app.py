import os
import sys
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

# Add root folder to sys.path for relative imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data_preprocessing import load_data
from src.database_helper import (
    init_db, register_user, authenticate_user, update_profile,
    add_to_wishlist, remove_from_wishlist, get_wishlist,
    toggle_like, get_likes, add_to_recently_viewed, get_recently_viewed
)
from src.recommendation_engine import RecommendationEngine

# Set page configurations
st.set_page_config(
    page_title="ApexCart - Premium E-Commerce Recommendation System",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------------------------------------------
# 1. INITIALIZE RESOURCES & DIRECTORIES
# ----------------------------------------------------
@st.cache_resource
def get_recommendation_engine():
    """Load or retrain the recommendation engine."""
    engine = RecommendationEngine()
    # Ensure data exists first
    engine.load_dataset()
    # Initialize SQLite database
    init_db(engine.users_df)
    # Load pre-trained models. If not present, train them.
    if not engine.load_all_models():
        with st.spinner("Training models for first-time use... This may take a few seconds."):
            engine.train_all_models()
    return engine

engine = get_recommendation_engine()

# Synchronize interaction logs to interactions.csv in real-time
def log_interaction_csv(user_id, product_id, rating=None, clicks=0, purchases=0):
    csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'interactions.csv')
    try:
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
        else:
            df = pd.DataFrame(columns=['user_id', 'product_id', 'rating', 'clicks', 'purchases'])
            
        # Check if record already exists
        mask = (df['user_id'] == user_id) & (df['product_id'] == product_id)
        if mask.any():
            idx = df[mask].index[0]
            if rating is not None:
                df.at[idx, 'rating'] = rating
            df.at[idx, 'clicks'] = int(df.at[idx, 'clicks']) + clicks
            df.at[idx, 'purchases'] = int(df.at[idx, 'purchases']) + purchases
        else:
            new_row = {
                'user_id': user_id,
                'product_id': product_id,
                'rating': rating if rating is not None else np.nan,
                'clicks': clicks,
                'purchases': purchases
            }
            df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
            
        df.to_csv(csv_path, index=False)
        # Force refresh dataset in recommendation engine cache
        engine.load_dataset()
    except Exception as e:
        st.error(f"Error logging interaction: {e}")

# Product category-to-image mapping
UNSPLASH_IMAGES = {
    'Electronics': 'https://images.unsplash.com/photo-1498049794561-7780e7231661?w=600&auto=format&fit=crop&q=60',
    'Fashion': 'https://images.unsplash.com/photo-1483985988355-763728e1935b?w=600&auto=format&fit=crop&q=60',
    'Home Decor': 'https://images.unsplash.com/photo-1513694203232-719a280e022f?w=600&auto=format&fit=crop&q=60',
    'Books': 'https://images.unsplash.com/photo-1544947950-fa07a98d237f?w=600&auto=format&fit=crop&q=60',
    'Beauty': 'https://images.unsplash.com/photo-1596462502278-27bfdc403348?w=600&auto=format&fit=crop&q=60'
}

# Get a deterministic product photo index
def get_product_image_url(product_id, category):
    """Deterministic image assigner using product ID hash to make items look unique."""
    base_url = UNSPLASH_IMAGES.get(category, UNSPLASH_IMAGES['Electronics'])
    # Modify query seed to get different variants from unsplash source if supported,
    # or return category default. Adding sig makes it look diverse.
    prod_num = int(''.join(filter(str.isdigit, product_id)))
    return f"{base_url}&sig={prod_num}"

# ----------------------------------------------------
# 2. SESSION STATE MANAGEMENT
# ----------------------------------------------------
if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False
if 'user' not in st.session_state:
    st.session_state.user = None
if 'current_page' not in st.session_state:
    st.session_state.current_page = 'Home'
if 'selected_product_id' not in st.session_state:
    st.session_state.selected_product_id = None
if 'recommender_model' not in st.session_state:
    st.session_state.recommender_model = 'SVD'
if 'theme' not in st.session_state:
    st.session_state.theme = 'Dark'

# ----------------------------------------------------
# 3. CSS DESIGN SYSTEM & UI INJECTIONS
# ----------------------------------------------------
def inject_custom_css():
    """Injects high-end glassmorphic theme styling rules."""
    is_dark = st.session_state.theme == 'Dark'
    
    # Theme configuration parameters
    bg_color = "#0F172A" if is_dark else "#F8FAFC"
    card_bg = "rgba(30, 41, 59, 0.65)" if is_dark else "rgba(255, 255, 255, 0.7)"
    text_color = "#F8FAFC" if is_dark else "#111827"
    subtext_color = "#94A3B8" if is_dark else "#4B5563"
    border_color = "rgba(255, 255, 255, 0.08)" if is_dark else "rgba(17, 24, 39, 0.08)"
    accent_gradient = "linear-gradient(135deg, #4F46E5 0%, #7C3AED 100%)"
    glow_shadow = "0 8px 32px 0 rgba(79, 70, 229, 0.15)" if is_dark else "0 8px 32px 0 rgba(79, 70, 229, 0.08)"
    
    st.markdown(f"""
        <style>
        /* Import Premium Fonts */
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');
        
        html, body, [data-testid="stAppViewContainer"] {{
            font-family: 'Outfit', sans-serif;
            background-color: {bg_color};
            color: {text_color};
        }}
        
        /* Glassmorphism Product Card */
        .product-card {{
            background: {card_bg};
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid {border_color};
            border-radius: 16px;
            padding: 16px;
            box-shadow: {glow_shadow};
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            margin-bottom: 20px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            height: 480px;
        }}
        
        .product-card:hover {{
            transform: translateY(-8px);
            box-shadow: 0 12px 40px 0 rgba(124, 58, 237, 0.25);
            border-color: rgba(124, 58, 237, 0.3);
        }}
        
        .product-image-container {{
            width: 100%;
            height: 180px;
            border-radius: 12px;
            overflow: hidden;
            margin-bottom: 12px;
            background-color: rgba(0,0,0,0.1);
        }}
        
        .product-image {{
            width: 100%;
            height: 100%;
            object-fit: cover;
            transition: transform 0.5s ease;
        }}
        
        .product-card:hover .product-image {{
            transform: scale(1.08);
        }}
        
        .category-badge {{
            display: inline-block;
            background: {accent_gradient};
            color: white;
            padding: 4px 10px;
            border-radius: 20px;
            font-size: 0.75rem;
            font-weight: 500;
            margin-bottom: 8px;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }}
        
        .product-title {{
            font-size: 1.15rem;
            font-weight: 600;
            margin: 4px 0 8px 0;
            color: {text_color};
            height: 52px;
            overflow: hidden;
            display: -webkit-box;
            -webkit-line-clamp: 2;
            -webkit-box-orient: vertical;
        }}
        
        .product-description {{
            font-size: 0.85rem;
            color: {subtext_color};
            margin-bottom: 12px;
            height: 40px;
            overflow: hidden;
            text-overflow: ellipsis;
        }}
        
        .price-rating-row {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-top: auto;
            padding-top: 8px;
        }}
        
        .product-price {{
            font-size: 1.25rem;
            font-weight: 700;
            color: #4F46E5;
        }}
        
        .product-rating {{
            font-size: 0.9rem;
            color: #F59E0B;
            font-weight: 600;
        }}
        
        /* Explanation Box */
        .explanation-box {{
            background: rgba(79, 70, 229, 0.08);
            border-left: 4px solid #4F46E5;
            padding: 8px 12px;
            border-radius: 0 8px 8px 0;
            font-size: 0.8rem;
            color: {subtext_color};
            margin-top: 8px;
            font-style: italic;
        }}
        
        /* Hero Banner */
        .hero-banner {{
            background: linear-gradient(135deg, rgba(79, 70, 229, 0.1) 0%, rgba(124, 58, 237, 0.15) 100%);
            border: 1px solid {border_color};
            border-radius: 20px;
            padding: 40px;
            margin-bottom: 30px;
            text-align: center;
            box-shadow: {glow_shadow};
        }}
        
        /* Glassmorphic KPI Cards */
        .kpi-card {{
            background: {card_bg};
            border: 1px solid {border_color};
            border-radius: 16px;
            padding: 24px;
            text-align: center;
            box-shadow: {glow_shadow};
        }}
        .kpi-value {{
            font-size: 2.5rem;
            font-weight: 700;
            background: -webkit-linear-gradient(45deg, #4F46E5, #7C3AED);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }}
        .kpi-label {{
            font-size: 0.95rem;
            color: {subtext_color};
            font-weight: 500;
            margin-top: 4px;
        }}
        
        /* Form inputs styling override */
        div[data-baseweb="input"] {{
            border-radius: 8px !important;
        }}
        button[kind="primary"] {{
            background: {accent_gradient} !important;
            border: none !important;
            border-radius: 8px !important;
        }}
        </style>
    """, unsafe_allow_html=True)

inject_custom_css()

# ----------------------------------------------------
# 4. SIDEBAR NAVIGATION
# ----------------------------------------------------
with st.sidebar:
    # Display logo
    logo_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'assets', 'logo.png')
    if os.path.exists(logo_path):
        st.image(logo_path, width=200)
    else:
        st.title("🛍️ ApexCart")
        
    st.markdown("---")
    
    # Theme Toggle
    theme_opt = st.toggle("Dark Mode Toggle", value=(st.session_state.theme == 'Dark'))
    new_theme = 'Dark' if theme_opt else 'Light'
    if new_theme != st.session_state.theme:
        st.session_state.theme = new_theme
        st.rerun()
        
    st.markdown("---")
    
    if st.session_state.logged_in:
        user = st.session_state.user
        st.markdown(f"### Welcome, **{user['username']}**")
        st.caption(f"User ID: `{user['user_id']}` | Location: `{user['location']}`")
        
        st.markdown("---")
        
        # Main Navigation Menu
        pages = {
            'Home': "🏠 Home Page",
            'Catalog': "🔍 Product Catalog",
            'Wishlist': "❤️ Wishlist & Likes",
            'Profile': "👤 User Profile",
            'Admin': "📊 Admin Dashboard"
        }
        
        for page_id, label in pages.items():
            if st.button(label, key=f"nav_{page_id}", use_container_width=True, 
                         type="primary" if st.session_state.current_page == page_id else "secondary"):
                st.session_state.current_page = page_id
                st.session_state.selected_product_id = None # clear product view
                st.rerun()
                
        st.markdown("---")
        
        # Recommendation Engine Option Selection
        st.markdown("### 🛠️ Recommender Engine Settings")
        model_options = {
            'SVD': 'Matrix Factorization (SVD)',
            'User-CF': 'User-Based Collaborative Filtering',
            'Item-CF': 'Item-Based Collaborative Filtering',
            'Content-Based': 'Content-Based Filtering (TF-IDF)',
            'Deep-Learning': 'Deep Learning (NCF)'
        }
        st.session_state.recommender_model = st.selectbox(
            "Select Personalization Algorithm",
            options=list(model_options.keys()),
            format_func=lambda x: model_options[x],
            index=list(model_options.keys()).index(st.session_state.recommender_model)
        )
        
        st.markdown("---")
        if st.button("🚪 Logout", use_container_width=True):
            st.session_state.logged_in = False
            st.session_state.user = None
            st.session_state.current_page = 'Home'
            st.session_state.selected_product_id = None
            st.rerun()
    else:
        st.markdown("### Authentication Required")
        st.caption("Please log in or register from the main screen to explore personalized e-commerce features.")

# ----------------------------------------------------
# 5. AUTHENTICATION PAGES (LOGIN / REGISTER)
# ----------------------------------------------------
def render_auth_page():
    st.markdown("<h2 style='text-align: center;'>Welcome to ApexCart Recommendation Engine</h2>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: gray;'>Sign in or create a new account to unlock dynamic, personalized recommendations.</p>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        tab_login, tab_register = st.tabs(["🔑 Sign In", "📝 Create Account"])
        
        with tab_login:
            st.markdown("### Sign In to Your Account")
            login_username = st.text_input("Username", key="login_username_input")
            login_password = st.text_input("Password", type="password", key="login_password_input")
            
            if st.button("Login", type="primary", use_container_width=True):
                if login_username and login_password:
                    user_info = authenticate_user(login_username, login_password)
                    if user_info:
                        st.session_state.logged_in = True
                        st.session_state.user = user_info
                        st.success("Successfully logged in!")
                        st.rerun()
                    else:
                        st.error("Invalid username or password.")
                else:
                    st.warning("Please fill in both fields.")
                    
        with tab_register:
            st.markdown("### Register a New Account")
            reg_username = st.text_input("Choose Username")
            reg_password = st.text_input("Choose Password", type="password")
            reg_email = st.text_input("Email Address")
            
            col_age, col_gen = st.columns(2)
            with col_age:
                reg_age = st.number_input("Age", min_value=12, max_value=100, value=25)
            with col_gen:
                reg_gender = st.selectbox("Gender", ["Male", "Female", "Non-binary", "Prefer not to say"])
                
            reg_loc = st.selectbox("Location", [
                'New York', 'Los Angeles', 'Chicago', 'Houston', 'Miami', 
                'Seattle', 'Boston', 'San Francisco', 'Austin', 'Denver'
            ])
            
            if st.button("Create Account", type="primary", use_container_width=True):
                if reg_username and reg_password and reg_email:
                    # Clean up username
                    clean_username = reg_username.strip().replace(" ", "_").lower()
                    success, user_details = register_user(
                        username=clean_username,
                        password=reg_password,
                        email=reg_email,
                        age=reg_age,
                        gender=reg_gender,
                        location=reg_loc
                    )
                    
                    if success:
                        # Append to users.csv to keep models in sync
                        csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'users.csv')
                        try:
                            users_df = pd.read_csv(csv_path)
                            new_user_row = pd.DataFrame([{
                                'user_id': user_details['user_id'],
                                'age': reg_age,
                                'gender': reg_gender,
                                'location': reg_loc
                            }])
                            users_df = pd.concat([users_df, new_user_row], ignore_index=True)
                            users_df.to_csv(csv_path, index=False)
                            # Reload dataset
                            engine.load_dataset()
                        except Exception as e:
                            st.warning(f"Metadata sync warning: {e}")
                            
                        st.success(f"Account registered successfully as user_{user_details['user_id'].lower()}!")
                        st.info("You can now log in using your credentials on the Sign In tab.")
                    else:
                        st.error("Username already taken. Please choose another.")
                else:
                    st.warning("Please fill in username, password, and email.")

# ----------------------------------------------------
# 6. SHARED COMPONENT: PRODUCT CARD RENDERER
# ----------------------------------------------------
def render_product_grid(products, card_prefix="grid", explanation_key="recommendation_score"):
    """Render products in columns dynamically with custom styling."""
    if not products:
        st.info("No products found matching the criteria.")
        return
        
    # Render in grids of 3 columns
    cols_per_row = 3
    for i in range(0, len(products), cols_per_row):
        row_products = products[i:i+cols_per_row]
        cols = st.columns(cols_per_row)
        
        for idx, item in enumerate(row_products):
            pid = item['product_id']
            img_url = get_product_image_url(pid, item['category'])
            
            with cols[idx]:
                score_str = ""
                if explanation_key in item and item[explanation_key] is not None:
                    score_str = f"<div class='product-rating'>🎯 Match Score: {item[explanation_key]}</div>"
                elif explanation_key == 'popularity_score' and 'popularity_score' in item:
                    score_str = f"<div class='product-rating'>🔥 Popularity: {item['popularity_score']}</div>"
                    
                st.markdown(f"""
                    <div class='product-card'>
                        <div>
                            <div class='product-image-container'>
                                <img src='{img_url}' class='product-image' />
                            </div>
                            <span class='category-badge'>{item['category']}</span>
                            <div class='product-title'>{item['product_name']}</div>
                            <div class='product-description'>{item['description']}</div>
                        </div>
                        <div>
                            <div class='price-rating-row'>
                                <span class='product-price'>${item['price']:.2f}</span>
                                <span class='product-rating'>⭐ {item['rating']:.1f}</span>
                            </div>
                            {score_str}
                            {"<div class='explanation-box'>" + item['rec_reason'] + "</div>" if 'rec_reason' in item else ""}
                        </div>
                    </div>
                """, unsafe_allow_html=True)
                
                # Add action button directly in Streamlit
                if st.button("🛍️ View Product Details", key=f"btn_{card_prefix}_{pid}", use_container_width=True):
                    # Set selected product in session
                    st.session_state.selected_product_id = pid
                    # Record click interaction
                    log_interaction_csv(st.session_state.user['user_id'], pid, clicks=1)
                    # Add to recently viewed
                    add_to_recently_viewed(st.session_state.user['user_id'], pid)
                    st.rerun()

# ----------------------------------------------------
# 7. PRODUCT DETAIL SCREEN
# ----------------------------------------------------
def render_product_detail(product_id):
    user_id = st.session_state.user['user_id']
    
    # Back to listing button
    if st.button("⬅️ Back to Catalog / Dashboard"):
        st.session_state.selected_product_id = None
        st.rerun()
        
    # Get product details
    matches = engine.products_df[engine.products_df['product_id'] == product_id]
    if matches.empty:
        st.error("Product not found.")
        return
        
    product = matches.iloc[0].to_dict()
    img_url = get_product_image_url(product_id, product['category'])
    
    col_img, col_info = st.columns([1, 1])
    
    with col_img:
        st.image(img_url, use_column_width=True, caption=product['product_name'])
        
    with col_info:
        st.markdown(f"<h1>{product['product_name']}</h1>", unsafe_allow_html=True)
        st.markdown(f"<h4><span style='background-color:#4F46E5; color:white; padding:4px 12px; border-radius:12px;'>{product['category']}</span></h4>", unsafe_allow_html=True)
        st.write("---")
        
        st.markdown(f"<h3>Price: <span style='color:#4F46E5;'>${product['price']:.2f}</span></h3>", unsafe_allow_html=True)
        st.markdown(f"<h4>Global Rating: ⭐ <span style='color:#F59E0B;'>{product['rating']:.1f} / 5.0</span></h4>", unsafe_allow_html=True)
        
        st.markdown("### Description")
        st.write(product['description'])
        st.write("---")
        
        # Interactive features (Wishlist, Like, Rating, Purchase)
        st.markdown("### Actions & Interactions")
        
        col_actions1, col_actions2 = st.columns(2)
        
        # 1. Wishlist action
        wishlist = get_wishlist(user_id)
        in_wishlist = product_id in wishlist
        with col_actions1:
            if in_wishlist:
                if st.button("💔 Remove from Wishlist", use_container_width=True):
                    remove_from_wishlist(user_id, product_id)
                    st.toast("Removed from Wishlist!")
                    st.rerun()
            else:
                if st.button("❤️ Add to Wishlist", use_container_width=True):
                    add_to_wishlist(user_id, product_id)
                    st.toast("Added to Wishlist!")
                    st.rerun()
                    
        # 2. Likes action
        liked_items = get_likes(user_id)
        is_liked = product_id in liked_items
        with col_actions2:
            like_label = "👎 Dislike" if is_liked else "👍 Like Product"
            if st.button(like_label, use_container_width=True):
                toggle_like(user_id, product_id)
                st.toast("Updated Likes!")
                st.rerun()
                
        st.write("---")
        
        # 3. Rate Product
        st.markdown("#### Rate this product")
        # Fetch existing rating from interactions logs if available
        user_inter = engine.interactions_df[(engine.interactions_df['user_id'] == user_id) & (engine.interactions_df['product_id'] == product_id)]
        current_rating = 3.0
        if not user_inter.empty and not pd.isna(user_inter['rating'].values[0]):
            current_rating = float(user_inter['rating'].values[0])
            st.caption(f"Your current rating: ⭐ **{current_rating:.1f}**")
            
        new_rating = st.slider("Rating Score", min_value=1.0, max_value=5.0, value=current_rating, step=0.5)
        if st.button("Submit Rating", type="primary"):
            log_interaction_csv(user_id, product_id, rating=new_rating)
            st.toast("Rating logged successfully!")
            st.rerun()
            
        # 4. Purchase Product
        st.markdown("#### Buy Product")
        if st.button("💳 Purchase Now", type="primary", use_container_width=True):
            log_interaction_csv(user_id, product_id, purchases=1)
            st.success("Purchase registered successfully! Transaction ID generated.")
            st.toast("Purchased!")
            
    st.write("---")
    
    # Bottom: Similar Products Recommendations (Content-based)
    st.markdown("### 🔄 Similar Products You May Like")
    with st.spinner("Retrieving similar products..."):
        similar_items = engine.get_similar_products(product_id, n=4)
        if similar_items:
            render_product_grid(similar_items, card_prefix="sim", explanation_key="similarity_score")
        else:
            st.caption("No similar products discovered.")

# ----------------------------------------------------
# 8. RENDER HOME DASHBOARD
# ----------------------------------------------------
def render_home_page():
    user = st.session_state.user
    user_id = user['user_id']
    
    # Hero Section
    st.markdown(f"""
        <div class='hero-banner'>
            <h1 style='margin:0 0 10px 0;'>Personalized Recommendations Just For You</h1>
            <p style='margin:0; font-size:1.15rem; opacity:0.85;'>Powered by Custom Machine Learning & Deep Neural Networks</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Main Recommendations Row
    st.markdown(f"### ✨ Top Picks For You (Algorithm: `{st.session_state.recommender_model}`)")
    with st.spinner("Fetching personalized matches..."):
        top_picks = engine.get_top_picks(user_id, model_type=st.session_state.recommender_model, n=3)
        render_product_grid(top_picks, card_prefix="picks", explanation_key="recommendation_score")
        
    st.write("---")
    
    # 2-Column Row: Recently Viewed recommendations & Trending Recommendations
    col_left, col_right = st.columns(2)
    
    with col_left:
        st.markdown("### 🔄 Inspired by Your Browsing History")
        recent_views = get_recently_viewed(user_id)
        if recent_views:
            with st.spinner("Retrieving items inspired by history..."):
                recent_recs = engine.get_recently_viewed_recommendations(user_id, recent_views, n=2)
                render_product_grid(recent_recs, card_prefix="recent", explanation_key="similarity_score")
        else:
            st.info("You haven't viewed any products yet. Go browse the catalog to see recommendations here!")
            
    with col_right:
        st.markdown("### 🔥 Trending Globally")
        with st.spinner("Loading trends..."):
            trends = engine.get_trending_products(n=2)
            render_product_grid(trends, card_prefix="trending", explanation_key="popularity_score")

# ----------------------------------------------------
# 9. RENDER CATALOG SCREEN
# ----------------------------------------------------
def render_catalog_page():
    user_id = st.session_state.user['user_id']
    st.markdown("## 🔍 Explore Product Catalog")
    
    # Filter row
    col_search, col_cat, col_price = st.columns([2, 1, 1])
    
    with col_search:
        search_query = st.text_input("Search products by name or keywords", placeholder="e.g. smartwatch, jacket, coffee...")
    with col_cat:
        categories = ["All"] + sorted(list(engine.products_df['category'].unique()))
        selected_cat = st.selectbox("Category Filter", categories)
    with col_price:
        max_price = float(engine.products_df['price'].max())
        min_price = float(engine.products_df['price'].min())
        price_range = st.slider("Price Limit ($)", min_value=min_price, max_value=max_price, value=max_price)
        
    # Apply filters
    filtered_df = engine.products_df.copy()
    
    if search_query:
        # Autocomplete search
        filtered_df = filtered_df[
            filtered_df['product_name'].str.contains(search_query, case=False) | 
            filtered_df['description'].str.contains(search_query, case=False)
        ]
        
    if selected_cat != "All":
        filtered_df = filtered_df[filtered_df['category'] == selected_cat]
        
    filtered_df = filtered_df[filtered_df['price'] <= price_range]
    
    # Sort option: Personalized or Popularity
    sort_opt = st.radio("Sort catalog by:", ["Personalized (Recommended)", "Overall Popularity", "Lowest Price"], horizontal=True)
    
    # Convert filtered DataFrame to records list for grid representation
    records = filtered_df.to_dict('records')
    
    if sort_opt == "Personalized (Recommended)" and engine.matrix_fact:
        # Sort using prediction scores
        for r in records:
            r['recommendation_score'] = round(engine.matrix_fact.predict_rating(user_id, r['product_id']), 2)
        records.sort(key=lambda x: x['recommendation_score'], reverse=True)
        render_product_grid(records, card_prefix="catalog", explanation_key="recommendation_score")
    elif sort_opt == "Overall Popularity":
        # Sort based on trending metric
        trends_map = {item['product_id']: item['popularity_score'] for item in engine.get_trending_products(n=50)}
        for r in records:
            r['popularity_score'] = trends_map.get(r['product_id'], 0.0)
        records.sort(key=lambda x: x.get('popularity_score', 0.0), reverse=True)
        render_product_grid(records, card_prefix="catalog", explanation_key="popularity_score")
    else:
        records.sort(key=lambda x: x['price'])
        render_product_grid(records, card_prefix="catalog", explanation_key=None)

# ----------------------------------------------------
# 10. RENDER WISHLIST & LIKES PAGE
# ----------------------------------------------------
def render_wishlist_page():
    user_id = st.session_state.user['user_id']
    st.markdown("## ❤️ My Wishlist & Liked Products")
    
    tab_wish, tab_likes = st.tabs(["⭐ Saved to Wishlist", "👍 Liked Items"])
    
    with tab_wish:
        wishlist_ids = get_wishlist(user_id)
        if wishlist_ids:
            wish_df = engine.products_df[engine.products_df['product_id'].isin(wishlist_ids)]
            render_product_grid(wish_df.to_dict('records'), card_prefix="wishlist", explanation_key=None)
        else:
            st.info("Your wishlist is empty. Browse the catalog and add products you love!")
            
    with tab_likes:
        liked_ids = get_likes(user_id)
        if liked_ids:
            like_df = engine.products_df[engine.products_df['product_id'].isin(liked_ids)]
            render_product_grid(like_df.to_dict('records'), card_prefix="likes", explanation_key=None)
        else:
            st.info("You haven't liked any products yet.")

# ----------------------------------------------------
# 11. RENDER PROFILE PAGE
# ----------------------------------------------------
def render_profile_page():
    user = st.session_state.user
    user_id = user['user_id']
    
    st.markdown("## 👤 User Profile Details")
    
    col_profile_view, col_profile_edit = st.columns(2)
    
    with col_profile_view:
        st.markdown("### Profile Summary")
        st.markdown(f"""
            - **User ID:** `{user['user_id']}`
            - **Username:** `user_{user['user_id'].lower()}`
            - **Registered Email:** `{user.get('email', 'N/A')}`
            - **Age Group:** `{user.get('age', 'N/A')} years`
            - **Gender Identity:** `{user.get('gender', 'N/A')}`
            - **Shipping/Delivery Region:** `{user.get('location', 'N/A')}`
        """)
        
        # Download Recommendation Report as CSV
        st.write("---")
        st.markdown("### 📥 Download Personalized Catalog Report")
        st.caption("Generate and download a comprehensive CSV report containing the SVD-recommended top 20 matches.")
        
        if st.button("Generate Report"):
            with st.spinner("Generating recommendation report..."):
                report_path = engine.generate_recommendation_report(user_id)
                if os.path.exists(report_path):
                    with open(report_path, 'r') as f:
                        csv_data = f.read()
                    st.download_button(
                        label="⬇️ Download Recommendation CSV",
                        data=csv_data,
                        file_name=f"apaxcart_recommendation_report_{user_id}.csv",
                        mime="text/csv",
                        use_container_width=True
                    )
                    st.success("Report generated and ready for download.")
                else:
                    st.error("Failed to generate report.")
                    
    with col_profile_edit:
        st.markdown("### Edit Profile Demographics")
        st.caption("Updating demographics will influence content-based and collaborative personalization criteria.")
        
        new_email = st.text_input("Email", value=user.get('email', ''))
        new_age = st.number_input("Age", min_value=12, max_value=100, value=int(user.get('age', 25)))
        new_gender = st.selectbox("Gender", ["Male", "Female", "Non-binary", "Prefer not to say"], 
                                  index=["Male", "Female", "Non-binary", "Prefer not to say"].index(user.get('gender', 'Male')))
        new_loc = st.selectbox("Location", [
            'New York', 'Los Angeles', 'Chicago', 'Houston', 'Miami', 
            'Seattle', 'Boston', 'San Francisco', 'Austin', 'Denver'
        ], index=['New York', 'Los Angeles', 'Chicago', 'Houston', 'Miami', 
                  'Seattle', 'Boston', 'San Francisco', 'Austin', 'Denver'].index(user.get('location', 'New York')))
        
        if st.button("Update Profile Details", type="primary"):
            update_profile(user_id, new_email, new_age, new_gender, new_loc)
            # Sync session state
            st.session_state.user['email'] = new_email
            st.session_state.user['age'] = new_age
            st.session_state.user['gender'] = new_gender
            st.session_state.user['location'] = new_loc
            st.success("Profile updated successfully in SQLite database!")
            st.rerun()

# ----------------------------------------------------
# 12. RENDER ADMIN DASHBOARD
# ----------------------------------------------------
def render_admin_page():
    st.markdown("## 📊 Recommender Engine Admin Dashboard")
    
    # 1. KPI Columns
    num_users = len(engine.users_df)
    num_products = len(engine.products_df)
    num_interactions = len(engine.interactions_df)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"""
            <div class='kpi-card'>
                <div class='kpi-value'>{num_users}</div>
                <div class='kpi-label'>Total Platform Users</div>
            </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
            <div class='kpi-card'>
                <div class='kpi-value'>{num_products}</div>
                <div class='kpi-label'>Active Product Catalog Size</div>
            </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
            <div class='kpi-card'>
                <div class='kpi-value'>{num_interactions}</div>
                <div class='kpi-label'>User Interaction Records</div>
            </div>
        """, unsafe_allow_html=True)
        
    st.write("---")
    
    # Navigation tabs inside Admin
    tab_analytics, tab_performance, tab_management = st.tabs(["📈 Platform Analytics", "🎯 Model Performance Metrics", "⚙️ Engine Training Control"])
    
    with tab_analytics:
        st.markdown("### User-Product Activity Analytics")
        
        col_charts_left, col_charts_right = st.columns(2)
        
        # 1. Most Viewed Products (clicks)
        with col_charts_left:
            clicks_df = engine.interactions_df.groupby('product_id').agg(
                views=('clicks', 'sum')
            ).reset_index()
            
            merged_clicks = pd.merge(clicks_df, engine.products_df, on='product_id').sort_values(by='views', ascending=False).head(10)
            
            fig_clicks = px.bar(
                merged_clicks,
                x='views',
                y='product_name',
                orientation='h',
                title="Top 10 Most Viewed Products",
                labels={'views': 'Clicks/Views', 'product_name': 'Product Title'},
                color='views',
                color_continuous_scale='plasma'
            )
            fig_clicks.update_layout(yaxis={'categoryorder':'total ascending'}, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig_clicks, use_container_width=True)
            
        # 2. Most Purchased Products (purchases)
        with col_charts_right:
            purchases_df = engine.interactions_df.groupby('product_id').agg(
                sales=('purchases', 'sum')
            ).reset_index()
            
            merged_sales = pd.merge(purchases_df, engine.products_df, on='product_id').sort_values(by='sales', ascending=False).head(10)
            
            fig_sales = px.bar(
                merged_sales,
                x='sales',
                y='product_name',
                orientation='h',
                title="Top 10 Most Purchased Products",
                labels={'sales': 'Units Sold', 'product_name': 'Product Title'},
                color='sales',
                color_continuous_scale='viridis'
            )
            fig_sales.update_layout(yaxis={'categoryorder':'total ascending'}, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig_sales, use_container_width=True)
            
        st.write("---")
        
        col_charts_bottom1, col_charts_bottom2 = st.columns(2)
        # 3. Category distribution
        with col_charts_bottom1:
            cat_df = engine.products_df['category'].value_counts().reset_index()
            cat_df.columns = ['category', 'count']
            
            fig_pie = px.pie(
                cat_df,
                values='count',
                names='category',
                title='Product Catalog Category Spread',
                color_discrete_sequence=px.colors.qualitative.Pastel
            )
            st.plotly_chart(fig_pie, use_container_width=True)
            
        # 4. Rating distribution
        with col_charts_bottom2:
            ratings_clean = engine.interactions_df['rating'].dropna()
            
            fig_hist = px.histogram(
                ratings_clean,
                x='rating',
                nbins=5,
                title="Distribution of Explicit Ratings Given by Users",
                labels={'rating': 'Stars Given'},
                color_discrete_sequence=['#7C3AED']
            )
            fig_hist.update_layout(bargap=0.1)
            st.plotly_chart(fig_hist, use_container_width=True)
            
    with tab_performance:
        st.markdown("### Recommendation Accuracy & Rank Evaluation")
        st.write("Calculates RMSE, MAE, Precision@10, Recall@10, and NDCG@10 on a train-test split (80/20) of the interactions matrix.")
        
        if st.button("⚡ Run Evaluation Metrics", type="primary"):
            with st.spinner("Running cross-validation metrics..."):
                try:
                    eval_results = engine.run_evaluation()
                    
                    # Convert to flat dataframe
                    flat_results = []
                    for model_name, metrics in eval_results.items():
                        metrics_copy = metrics.copy()
                        metrics_copy['Algorithm Model'] = model_name
                        flat_results.append(metrics_copy)
                        
                    df_eval = pd.DataFrame(flat_results)
                    # Reorder columns
                    cols = ['Algorithm Model', 'RMSE', 'MAE', 'Precision@10', 'Recall@10', 'NDCG@10']
                    df_eval = df_eval[cols]
                    
                    # Display Table
                    st.dataframe(df_eval.style.highlight_max(subset=['Precision@10', 'Recall@10', 'NDCG@10'], color='#7C3AED')
                                            .highlight_min(subset=['RMSE', 'MAE'], color='#4F46E5'), use_container_width=True)
                    
                    # Visual Comparison
                    st.markdown("#### Precision vs Recall Comparison")
                    df_melted = df_eval.melt(id_vars='Algorithm Model', value_vars=['Precision@10', 'Recall@10', 'NDCG@10'], 
                                            var_name='Metric', value_name='Score')
                    
                    fig_compare = px.bar(
                        df_melted,
                        x='Algorithm Model',
                        y='Score',
                        color='Metric',
                        barmode='group',
                        title="Model Ranking Performance Score Comparison (Higher is Better)",
                        color_discrete_sequence=['#4F46E5', '#7C3AED', '#EC4899']
                    )
                    st.plotly_chart(fig_compare, use_container_width=True)
                except Exception as e:
                    st.error(f"Error evaluating models: {e}")
                    st.info("Make sure dependencies are fully installed, and SVD/NCF weights are present.")
                    
    with tab_management:
        st.markdown("### Engine Training Control Panel")
        st.write("Retrain the models dynamically to include fresh ratings, views, and purchase logs generated during testing.")
        
        col_t1, col_t2 = st.columns(2)
        with col_t1:
            st.info("Retraining fits all 5 models (User CF, Item CF, Content-Based TF-IDF, SVD Matrix Factorization, and NCF Neural Network) and overwrites saved weights in `models/`.")
            
        with col_t2:
            if st.button("🏋️ Train Recommendation Models Now", use_container_width=True):
                with st.spinner("Retraining recommendation models..."):
                    try:
                        engine.train_all_models()
                        st.success("All models successfully retrained and cached!")
                        st.balloons()
                    except Exception as e:
                        st.error(f"Training failed: {e}")

# ----------------------------------------------------
# 13. APP ENTRYPOINT CONTROLLER
# ----------------------------------------------------
def main():
    if not st.session_state.logged_in:
        render_auth_page()
    else:
        # Route page views
        if st.session_state.selected_product_id is not None:
            render_product_detail(st.session_state.selected_product_id)
        elif st.session_state.current_page == 'Home':
            render_home_page()
        elif st.session_state.current_page == 'Catalog':
            render_catalog_page()
        elif st.session_state.current_page == 'Wishlist':
            render_wishlist_page()
        elif st.session_state.current_page == 'Profile':
            render_profile_page()
        elif st.session_state.current_page == 'Admin':
            render_admin_page()

if __name__ == "__main__":
    main()
