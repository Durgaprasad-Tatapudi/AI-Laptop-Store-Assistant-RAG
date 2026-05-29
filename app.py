"""
AI Laptop Store Assistant — Streamlit Application
A modern UI powered by Pinecone RAG and Gemini.
"""

import streamlit as st
import time
import os
from rag_agent import LaptopStoreAgent

# ──────────────────────────────────────────────
# ENVIRONMENT VALIDATION (Phase 9 Security)
# ──────────────────────────────────────────────
REQUIRED_VARS = ["PINECONE_API_KEY", "GOOGLE_API_KEY"]
missing = [v for v in REQUIRED_VARS if not os.getenv(v)]
if missing:
    st.error(f"🚨 Missing Critical Secrets: {', '.join(missing)}. Please check your .env file or Streamlit Secrets.")
    st.stop()

# ──────────────────────────────────────────────
# PAGE CONFIG
# ──────────────────────────────────────────────

st.set_page_config(
    page_title="AI Laptop Store Assistant",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ──────────────────────────────────────────────
# CUSTOM CSS
# ──────────────────────────────────────────────

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Header */
.main-header {
    background: linear-gradient(135deg, #1A2980 0%, #26D0CE 100%);
    padding: 2rem 3rem;
    border-radius: 20px;
    margin-bottom: 2rem;
    text-align: center;
    box-shadow: 0 10px 40px rgba(26, 41, 128, 0.2);
    color: white;
}
.main-header h1 {
    font-size: 2.8rem;
    font-weight: 800;
    margin: 0;
    letter-spacing: -1px;
}
.main-header p {
    font-size: 1.1rem;
    font-weight: 500;
    margin: 0.5rem 0 0 0;
    opacity: 0.9;
}

/* Section Dividers */
hr.solid {
    border-top: 1px solid #E2E8F0;
    margin: 2rem 0;
}

/* Filter Panel Container */
.filter-panel {
    background: #F8FAFC;
    padding: 1.5rem;
    border-radius: 12px;
    border: 1px solid #E2E8F0;
    margin-bottom: 2rem;
}

/* Laptop Card */
.laptop-card {
    background: white;
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 1.5rem;
    border: 1px solid #E2E8F0;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -1px rgba(0, 0, 0, 0.03);
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    height: 100%;
    display: flex;
    flex-direction: column;
}
.laptop-card.highlight-gaming {
    border: 2px solid #EC4899;
    box-shadow: 0 10px 25px rgba(236, 72, 153, 0.15);
}
.laptop-card.highlight-student {
    border: 2px solid #3B82F6;
    box-shadow: 0 10px 25px rgba(59, 130, 246, 0.15);
}
.laptop-card.highlight-top {
    border: 2px solid #F59E0B; /* Amber for top recommended */
    box-shadow: 0 10px 25px rgba(245, 158, 11, 0.15);
}
.laptop-card:hover {
    transform: translateY(-5px);
    box-shadow: 0 20px 25px -5px rgba(0, 0, 0, 0.1), 0 10px 10px -5px rgba(0, 0, 0, 0.04);
}
.card-header {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    margin-bottom: 1rem;
}
.card-title {
    font-size: 1.1rem;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.3;
}
.card-brand {
    background: #F1F5F9;
    color: #334155;
    padding: 2px 8px;
    border-radius: 6px;
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}
.card-category {
    display: inline-block;
    background: #E0E7FF;
    color: #4338CA;
    padding: 4px 10px;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 600;
    margin-bottom: 1rem;
}
.card-body {
    flex-grow: 1;
}
.card-spec {
    font-size: 0.85rem;
    color: #475569;
    margin: 6px 0;
    display: flex;
    align-items: center;
}
.card-spec strong {
    color: #1E293B;
    min-width: 80px;
}
.card-price {
    font-size: 1.4rem;
    font-weight: 800;
    color: #059669;
    margin-top: 1.5rem;
    padding-top: 1rem;
    border-top: 1px solid #F1F5F9;
}

/* Chatbot Area */
.chat-container {
    background: #F8FAFC;
    border-radius: 16px;
    padding: 1.5rem;
    border: 1px solid #E2E8F0;
    height: 100%;
}

.section-title {
    font-size: 1.4rem;
    font-weight: 700;
    color: #0F172A;
    margin-bottom: 1.2rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

/* Quick Buttons */
.stButton button {
    border-radius: 20px !important;
    border: 1px solid #CBD5E1 !important;
    color: #334155 !important;
    background: white !important;
    transition: all 0.2s !important;
}
.stButton button:hover {
    border-color: #3B82F6 !important;
    color: #3B82F6 !important;
    box-shadow: 0 4px 6px -1px rgba(59, 130, 246, 0.1) !important;
}

/* Comparison Table */
table.compare-table {
    width: 100%;
    border-collapse: collapse;
    margin-top: 1rem;
}
table.compare-table th, table.compare-table td {
    padding: 12px 15px;
    border: 1px solid #E2E8F0;
    text-align: left;
}
table.compare-table th {
    background-color: #F8FAFC;
    font-weight: 700;
}
.highlight-better {
    background-color: #D1FAE5; /* Light green */
    font-weight: bold;
    color: #065F46;
}
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────
# INITIALIZE AGENT (cached)
# ──────────────────────────────────────────────

@st.cache_resource(show_spinner="🔧 Initializing AI Store Agent & Pinecone...")
def init_agent():
    return LaptopStoreAgent()

try:
    agent = init_agent()
except Exception as e:
    st.error(f"Failed to initialize the agent. Error: {e}")
    st.stop()

# ──────────────────────────────────────────────
# SESSION STATE
# ──────────────────────────────────────────────

if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        {"role": "assistant", "content": "🙏 Mana Laptop Store ki swagatam!\nMee requirements cheppandi, nenu best laptop suggest chestha."}
    ]

if "quick_query" not in st.session_state:
    st.session_state.quick_query = None

def trigger_quick_query(query):
    st.session_state.quick_query = query

# ──────────────────────────────────────────────
# HEADER
# ──────────────────────────────────────────────

st.markdown("""
<div class="main-header">
    <h1>AI Laptop Store Assistant</h1>
    <p>Find the perfect laptop with help from our AI store assistant.</p>
</div>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────
# TOP SEARCH BAR
# ──────────────────────────────────────────────

search_col, _ = st.columns([3, 1])
with search_col:
    search_query = st.text_input(
        "Search",
        placeholder="Search laptops (gaming, student, programming, budget etc.)",
        label_visibility="collapsed",
        key="main_search"
    )

st.markdown("<hr class='solid'>", unsafe_allow_html=True)

# ──────────────────────────────────────────────
# SMART RECOMMENDATION UX HIGHLIGHTING
# ──────────────────────────────────────────────
highlight_class_map = {}
search_lower = search_query.lower()
if "gaming" in search_lower:
    highlight_class_map["Gaming"] = "highlight-gaming"
elif "student" in search_lower or "budget" in search_lower:
    highlight_class_map["Student"] = "highlight-student"


# ──────────────────────────────────────────────
# CARD RENDERER HELPER
# ──────────────────────────────────────────────

def render_laptop_card(laptop, hl_class=""):
    price_val = laptop.get('price', '')
    price_str = f"₹{price_val:,}" if isinstance(price_val, (int, float)) else f"₹{price_val}"
    cat = laptop.get('category', 'General')
    if not hl_class:
        hl_class = highlight_class_map.get(cat, "")
        
    card_html = f"""
    <div class="laptop-card {hl_class}">
        <div class="card-header">
            <div class="card-title">{laptop.get('laptop_name', 'Laptop')}</div>
            <span class="card-brand">{laptop.get('brand', 'Unknown')}</span>
        </div>
        <span class="card-category">{cat}</span>
        <div class="card-body">
            <div class="card-spec"><strong>🔧 Processor</strong> {laptop.get('processor', 'N/A')}</div>
            <div class="card-spec"><strong>💾 RAM</strong> {laptop.get('ram', 'N/A')}</div>
            <div class="card-spec"><strong>💽 Storage</strong> {laptop.get('storage', 'N/A')}</div>
            <div class="card-spec"><strong>🎮 GPU</strong> {laptop.get('gpu', 'Integrated')}</div>
        </div>
        <div class="card-price">{price_str}</div>
    </div>
    """
    st.markdown(card_html, unsafe_allow_html=True)

# ──────────────────────────────────────────────
# LAYOUT: STORE (LEFT) | AI CHATBOT (RIGHT)
# ──────────────────────────────────────────────

left_col, right_col = st.columns([1.6, 1], gap="large")

# ━━━━━━━━━━ LEFT: LAPTOP STORE ━━━━━━━━━━
with left_col:
    store_tab, compare_tab = st.tabs(["🛍️ Store Home", "⚖️ Compare Laptops"])
    
    with store_tab:
        # Sections: Top Recommended, Gaming, Student, Programming, All Laptops
        
        # --- Top Recommended ---
        st.markdown('<div class="section-title">🏆 Top Recommended Laptops</div>', unsafe_allow_html=True)
        top_laptops = agent.get_top_recommended(limit=4)
        cols = st.columns(2)
        for i, laptop in enumerate(top_laptops):
            with cols[i % 2]:
                render_laptop_card(laptop, hl_class="highlight-top")
                
        st.markdown("<hr style='border: 1px dashed #E2E8F0'>", unsafe_allow_html=True)
        
        # --- Smart Category Sections ---
        cat_tabs = st.tabs(["🎮 Gaming", "💻 Programming", "🎓 Student"])
        
        with cat_tabs[0]:
            gaming_laptops = agent.get_laptops_by_category("Gaming", limit=2)
            cols = st.columns(2)
            for i, laptop in enumerate(gaming_laptops):
                with cols[i % 2]:
                    render_laptop_card(laptop, hl_class="highlight-gaming")
                    
        with cat_tabs[1]:
            coding_laptops = agent.get_laptops_by_category("Programming", limit=2)
            cols = st.columns(2)
            for i, laptop in enumerate(coding_laptops):
                with cols[i % 2]:
                    render_laptop_card(laptop)
                    
        with cat_tabs[2]:
            student_laptops = agent.get_laptops_by_category("Student", limit=2)
            cols = st.columns(2)
            for i, laptop in enumerate(student_laptops):
                with cols[i % 2]:
                    render_laptop_card(laptop, hl_class="highlight-student")

        st.markdown("<hr style='border: 1px dashed #E2E8F0'>", unsafe_allow_html=True)
        
        # --- Explore All & Filters ---
        st.markdown('<div class="section-title">🔍 Explore All Laptops</div>', unsafe_allow_html=True)
        
        with st.expander("🎛️ Advanced Filters", expanded=False):
            f_col1, f_col2, f_col3 = st.columns(3)
            brands = ["All"] + agent.get_brands()
            selected_brand = f_col1.selectbox("🏢 Brand", brands)
            
            ram_options = ["All"] + agent.get_ram_options()
            selected_ram = f_col2.selectbox("💾 RAM", ram_options)
            
            categories = ["All"] + agent.get_categories()
            selected_category = f_col3.selectbox("📂 Category", categories)
            
            min_price, max_price = agent.get_price_range()
            price_range = st.slider(
                "💰 Price Range (₹)",
                min_value=int(min_price),
                max_value=int(max_price),
                value=(int(min_price), int(max_price)),
                step=1000,
                format="₹%d"
            )
            
        def filter_laptops(laptops, brand, ram, category, pricing, search):
            filtered = laptops.copy()
            if brand != "All": filtered = [l for l in filtered if l.get("brand") == brand]
            if ram != "All": filtered = [l for l in filtered if l.get("ram") == ram]
            if category != "All": filtered = [l for l in filtered if l.get("category") == category]
            filtered = [l for l in filtered if pricing[0] <= l.get("price", 0) <= pricing[1]]
            if search:
                sl = search.lower()
                filtered = [
                    l for l in filtered
                    if (sl in l.get("laptop_name", "").lower() or 
                        sl in l.get("category", "").lower() or 
                        sl in l.get("brand", "").lower() or
                        sl in l.get("processor", "").lower())
                ]
            return filtered

        filtered_laptops = filter_laptops(
            agent.get_all_laptops(), selected_brand, selected_ram, selected_category, price_range, search_query
        )
        
        st.caption(f"Showing {len(filtered_laptops)} results")

        if not filtered_laptops:
            st.info("😕 No laptops match your current search/filters.")
        else:
            for i in range(0, len(filtered_laptops), 2):
                cols = st.columns(2)
                row_laptops = filtered_laptops[i:i+2]
                for j, laptop in enumerate(row_laptops):
                    with cols[j]:
                        render_laptop_card(laptop)
                        
    with compare_tab:
        st.markdown('<div class="section-title">⚖️ Compare Laptops</div>', unsafe_allow_html=True)
        st.write("Select two laptops to compare their specifications.")
        
        all_laptops = agent.get_all_laptops()
        laptop_names = [l.get("laptop_name") for l in all_laptops]
        
        c_col1, c_col2 = st.columns(2)
        with c_col1:
            l1_name = st.selectbox("Laptop 1", laptop_names, index=0)
        with c_col2:
            l2_name = st.selectbox("Laptop 2", laptop_names, index=1 if len(laptop_names) > 1 else 0)
            
        if l1_name and l2_name:
            l1 = next((l for l in all_laptops if l.get("laptop_name") == l1_name), None)
            l2 = next((l for l in all_laptops if l.get("laptop_name") == l2_name), None)
            
            if l1 and l2:
                # Basic parsing to find better specs (higher is better for ram/storage, lower is better for price)
                def get_num(s):
                    return int(''.join(filter(str.isdigit, str(s))) or 0)
                
                ram1, ram2 = get_num(l1.get("ram")), get_num(l2.get("ram"))
                price1, price2 = get_num(l1.get("price")), get_num(l2.get("price"))
                
                table_html = f"""
                <table class="compare-table">
                    <tr>
                        <th>Specification</th>
                        <th>{l1.get('laptop_name')}</th>
                        <th>{l2.get('laptop_name')}</th>
                    </tr>
                    <tr>
                        <td>Brand</td>
                        <td>{l1.get('brand')}</td>
                        <td>{l2.get('brand')}</td>
                    </tr>
                    <tr>
                        <td>Category</td>
                        <td>{l1.get('category')}</td>
                        <td>{l2.get('category')}</td>
                    </tr>
                    <tr>
                        <td>Processor</td>
                        <td>{l1.get('processor')}</td>
                        <td>{l2.get('processor')}</td>
                    </tr>
                    <tr>
                        <td>RAM</td>
                        <td class="{'highlight-better' if ram1 > ram2 else ''}">{l1.get('ram')}</td>
                        <td class="{'highlight-better' if ram2 > ram1 else ''}">{l2.get('ram')}</td>
                    </tr>
                    <tr>
                        <td>Storage</td>
                        <td>{l1.get('storage')}</td>
                        <td>{l2.get('storage')}</td>
                    </tr>
                    <tr>
                        <td>GPU</td>
                        <td>{l1.get('gpu')}</td>
                        <td>{l2.get('gpu')}</td>
                    </tr>
                    <tr>
                        <td>Price</td>
                        <td class="{'highlight-better' if price1 < price2 else ''}">₹{price1:,}</td>
                        <td class="{'highlight-better' if price2 < price1 else ''}">₹{price2:,}</td>
                    </tr>
                </table>
                """
                st.markdown(table_html, unsafe_allow_html=True)
                
                st.info("💡 Highlighted cells indicate a superior specification (e.g. higher RAM or lower price).")
        

# ━━━━━━━━━━ RIGHT: AI CHATBOT ━━━━━━━━━━
with right_col:
    st.markdown('<div class="section-title">🤖 AI Store Assistant</div>', unsafe_allow_html=True)
    
    # Quick Action Buttons
    st.markdown("<div style='margin-bottom: 0.5rem; color: #64748B; font-size: 0.9rem;'>Quick Questions:</div>", unsafe_allow_html=True)
    q_col1, q_col2 = st.columns(2)
    with q_col1:
        st.button("🎮 Gaming Laptop", on_click=trigger_quick_query, args=("gaming laptop kavali",), width='stretch')
        st.button("🎓 Student Laptop", on_click=trigger_quick_query, args=("college student kosam best laptop",), width='stretch')
        st.button("💻 Programming", on_click=trigger_quick_query, args=("coding and programming kosam laptop suggest cheyyi",), width='stretch')
    with q_col2:
        st.button("💰 Under 60000", on_click=trigger_quick_query, args=("60000 budget lo best laptop cheppu",), width='stretch')
        st.button("⚖️ Dell vs HP", on_click=trigger_quick_query, args=("Dell vs HP compare cheyyi",), width='stretch')
        st.button("🏢 Office Laptop", on_click=trigger_quick_query, args=("office work kosam lightweight laptop kavali",), width='stretch')
    
    st.markdown("<br>", unsafe_allow_html=True)

    # Chat UI
    chat_container = st.container(height=650)
    
    with chat_container:
        for msg in st.session_state.chat_history:
            avatar_icon = "🧑" if msg["role"] == "user" else "🛒"
            with st.chat_message(msg["role"], avatar=avatar_icon):
                st.markdown(msg["content"])
                
    # Input area
    user_input = st.chat_input("Type your question... (e.g. 'gaming laptop kavali')")

    # Handle input (either from chat box or quick buttons)
    query_to_process = user_input
    if st.session_state.quick_query:
        query_to_process = st.session_state.quick_query
        st.session_state.quick_query = None # Reset
        
    if query_to_process:
        # Show User Message
        st.session_state.chat_history.append({"role": "user", "content": query_to_process})
        with chat_container:
            with st.chat_message("user", avatar="🧑"):
                st.markdown(query_to_process)
        
        # Show Assistant Response
        with chat_container:
            with st.chat_message("assistant", avatar="🛒"):
                with st.spinner("🧠 Mee kosam best options search chesthunnanu..."):
                    # Pass chat history for conversation memory
                    response = agent.ask(query_to_process, chat_history=st.session_state.chat_history)
                st.markdown(response)
                
        st.session_state.chat_history.append({"role": "assistant", "content": response})
        st.rerun()
