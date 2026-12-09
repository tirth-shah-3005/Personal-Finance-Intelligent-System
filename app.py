import os, sqlite3, hashlib, secrets, hmac, uuid
from pathlib import Path
from datetime import date

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib

# ============================================================
# FINORA | Separate Kaggle Dataset Intelligence + Personal Finance
# ============================================================
st.set_page_config(page_title="FINORA | Finance Intelligence", page_icon="💎", layout="wide", initial_sidebar_state="expanded")

BASE_DIR = Path(__file__).resolve().parent
REPORT_DIR = BASE_DIR / "reports"
MODEL_DIR = BASE_DIR / "models"
USER_DB_DIR = BASE_DIR / "user_databases"
AUTH_DB = BASE_DIR / "auth.db"
DATA_PATH = REPORT_DIR / "cleaned_transactions.csv"
USER_DB_DIR.mkdir(exist_ok=True)

# Bright, colourful fintech theme
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');
:root { --ink:#202044; --muted:#777894; --purple:#7657F6; --cyan:#21C7D9; --pink:#F36AA8; --lime:#B8E65A; }
.stApp { background:linear-gradient(135deg,#F8F7FF 0%,#F1FBFF 48%,#FFF5F8 100%); color:var(--ink); font-family:'DM Sans',sans-serif; }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#241B55 0%,#382A78 58%,#4B3A91 100%); }
[data-testid="stSidebar"] * { color:#F8F7FF !important; }
[data-testid="stSidebar"] [data-testid="stRadio"] label { padding:7px 9px; border-radius:9px; }
.block-container { padding-top:1.7rem; padding-bottom:3rem; max-width:1500px; }
h1,h2,h3 { color:#242247 !important; font-family:'Space Grotesk',sans-serif !important; }
.hero { background:linear-gradient(110deg,#7657F6 0%,#8D67F7 48%,#21C7D9 100%); padding:27px 30px; border-radius:22px; color:white; box-shadow:0 12px 30px #7864dc30; margin-bottom:22px; }
.hero h1 { color:white !important; font-size:34px; margin:0; }
.hero p { color:#F4F2FF; margin:7px 0 0 0; }
.kpi { border-radius:18px; padding:18px 20px; min-height:125px; box-shadow:0 8px 22px #30285b12; border:1px solid #ffffffb8; }
.kpi .label {font-size:12px;font-weight:800;letter-spacing:.8px;color:#5E5D7D;text-transform:uppercase;}
.kpi .value {font-family:'Space Grotesk';font-size:26px;font-weight:700;color:#25234A;margin-top:8px;}
.kpi .hint {font-size:12px;color:#696987;margin-top:3px;}
.card-purple {background:linear-gradient(135deg,#EEE9FF,#F8F5FF)} .card-cyan {background:linear-gradient(135deg,#DDFBFF,#F2FEFF)}
.card-pink {background:linear-gradient(135deg,#FFE5F0,#FFF5F9)} .card-lime {background:linear-gradient(135deg,#F0FBD9,#FAFFF0)}
div[data-testid="stMetric"] {background:white;border:1px solid #E9E5FF;padding:15px;border-radius:15px;box-shadow:0 5px 18px #30285b0c;}
div[data-testid="stForm"] {background:#FFFFFFD9;border:1px solid #E8E4FF;padding:20px;border-radius:17px;}
.stButton>button, .stDownloadButton>button, button[kind="primary"] {background:linear-gradient(90deg,#7657F6,#21BFD4);color:white;border:0;border-radius:11px;font-weight:700;min-height:42px;}
.stButton>button:hover,.stDownloadButton>button:hover {color:white;border:0;filter:brightness(1.06);}
[data-testid="stDataFrame"] {border:1px solid #E8E4FF;border-radius:12px;overflow:hidden;}
hr {border-color:#E8E4FF;}
.small-note {color:#777894;font-size:12px;}

/* =========================================
   FINORA TEXT COLOUR FIX
   ========================================= */

/* SIDEBAR: KEEP ALL TEXT WHITE */
[data-testid="stSidebar"],
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] div,
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] strong,
[data-testid="stSidebar"] small,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] *,
[data-testid="stSidebar"] [data-testid="stRadio"] *,
[data-testid="stSidebar"] [role="radiogroup"] * {
    color: #FFFFFF !important;
}

/* MAIN ANALYSIS AREA: CHARCOAL TEXT */
.stApp .main p,
.stApp .main li,
.stApp .main label,
.stApp .main h1,
.stApp .main h2,
.stApp .main h3,
.stApp .main h4,
.stApp .main [data-testid="stMetricLabel"],
.stApp .main [data-testid="stMetricValue"],
.stApp .main [data-testid="stCaptionContainer"],
.stApp .main [data-testid="stMarkdownContainer"] {
    color: #25283D !important;
}

/* INPUT TEXT */
.stApp .main input,
.stApp .main textarea {
    color: #25283D !important;
    background-color: #FFFFFF !important;
}

/* HERO BANNER: WHITE TEXT */
.stApp .main .hero,
.stApp .main .hero h1,
.stApp .main .hero p {
    color: #FFFFFF !important;
}

/* BUTTONS: WHITE TEXT */
.stButton button,
.stDownloadButton button,
.stFormSubmitButton button {
    color: #FFFFFF !important;
}

/* FORCE DARK TEXT ON MAIN DASHBOARD */

/* Metric cards */
.stApp [data-testid="stMetric"] label,
.stApp [data-testid="stMetric"] [data-testid="stMetricLabel"],
.stApp [data-testid="stMetric"] [data-testid="stMetricValue"],
.stApp [data-testid="stMetric"] [data-testid="stMetricDelta"],
.stApp [data-testid="stMetric"] * {
    color: #25283D !important;
}

/* Plotly chart labels and legends */
.stApp .js-plotly-plot text,
.stApp .js-plotly-plot .xtick text,
.stApp .js-plotly-plot .ytick text,
.stApp .js-plotly-plot .legend text,
.stApp .js-plotly-plot .g-xtitle text,
.stApp .js-plotly-plot .g-ytitle text {
    fill: #25283D !important;
    color: #25283D !important;
}

/* Main page headings and text */
.stApp .main h1,
.stApp .main h2,
.stApp .main h3,
.stApp .main p,
.stApp .main label {
    color: #25283D !important;
}

/* Preserve white sidebar and hero text */
[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

.hero, .hero h1, .hero p {
    color: #FFFFFF !important;
}

/* LOGIN & REGISTER PAGE TEXT FIX */

/* Username and Password labels */
.stTextInput label,
.stTextInput label p,
[data-testid="stForm"] label,
[data-testid="stForm"] label p {
    color: #252525 !important;
    font-weight: 600 !important;
}

/* Input boxes */
.stTextInput input,
[data-testid="stTextInput"] input {
    color: #000000 !important;
    background-color: #FFFFFF !important;
    -webkit-text-fill-color: #000000 !important;
    caret-color: #000000 !important;
}

/* Input placeholder */
.stTextInput input::placeholder {
    color: #555555 !important;
    opacity: 1 !important;
}

/* Login and Register tabs */
.stTabs [data-baseweb="tab"] {
    color: #252525 !important;
}

/* Keep button text white */
.stFormSubmitButton button {
    color: #FFFFFF !important;
}

</style>
""", unsafe_allow_html=True)


# --------------------------- AUTH + DATABASE ---------------------------
def connect(path):
    return sqlite3.connect(str(path), timeout=20)

def init_auth():
    with connect(AUTH_DB) as con:
        con.execute("CREATE TABLE IF NOT EXISTS users (username TEXT PRIMARY KEY, salt TEXT NOT NULL, password_hash TEXT NOT NULL)")

def password_hash(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 310000).hex()

def register(username, password):
    username = username.strip().lower()
    if not username or len(username) < 3: return False, "Username must contain at least 3 characters."
    if len(password) < 8: return False, "Use a password with at least 8 characters."
    salt = secrets.token_hex(16)
    try:
        with connect(AUTH_DB) as con:
            con.execute("INSERT INTO users VALUES (?,?,?)", (username, salt, password_hash(password, salt)))
        init_user_db(username)
        return True, "Account created. You can now log in."
    except sqlite3.IntegrityError:
        return False, "That username is already registered."

def login(username, password):
    with connect(AUTH_DB) as con:
        row = con.execute("SELECT salt,password_hash FROM users WHERE username=?", (username.strip().lower(),)).fetchone()
    return bool(row and hmac.compare_digest(password_hash(password, row[0]), row[1]))

def user_db_path(username):
    safe_id = hashlib.sha256(username.encode()).hexdigest()[:24]
    return USER_DB_DIR / f"user_{safe_id}.db"

def init_user_db(username):
    with connect(user_db_path(username)) as con:
        con.execute("""CREATE TABLE IF NOT EXISTS transactions (
            transaction_id TEXT PRIMARY KEY, date TEXT NOT NULL,
            transaction_type TEXT NOT NULL CHECK(transaction_type IN ('income','expense')),
            category TEXT NOT NULL, amount_inr REAL NOT NULL CHECK(amount_inr > 0),
            payment_mode TEXT, location TEXT, notes TEXT)""")

def load_user_data(username):
    init_user_db(username)
    with connect(user_db_path(username)) as con:
        df = pd.read_sql_query("SELECT * FROM transactions ORDER BY date DESC", con)
    if not df.empty: df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df

def add_user_transaction(username, values):
    with connect(user_db_path(username)) as con:
        con.execute("INSERT INTO transactions VALUES (?,?,?,?,?,?,?,?)", values)

def delete_user_transaction(username, transaction_id):
    with connect(user_db_path(username)) as con:
        con.execute("DELETE FROM transactions WHERE transaction_id=?", (transaction_id,))

init_auth()

# --------------------------- COMMON HELPERS ---------------------------
def money(value): return f"₹{float(value):,.0f}"

def hero(title, subtitle, tag="FINORA"):
    st.markdown(f'<div class="hero"><div style="font-size:11px;font-weight:800;letter-spacing:1.5px;opacity:.85">{tag}</div><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)

def kpi(label, value, hint, colour="purple"):
    st.markdown(f'<div class="kpi card-{colour}"><div class="label">{label}</div><div class="value">{value}</div><div class="hint">{hint}</div></div>', unsafe_allow_html=True)

def chart_layout(fig, height=360):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,.85)",
        font=dict(
            color="#25283D",
            family="DM Sans",
            size=14
        ),
        title_font=dict(color="#202238"),
        legend=dict(
            font=dict(color="#25283D", size=13)
        ),
        margin=dict(l=15, r=15, t=35, b=15),
        height=height
    )

    fig.update_xaxes(
        showgrid=False,
        color="#25283D",
        tickfont=dict(color="#25283D", size=13),
        title_font=dict(color="#25283D")
    )

    fig.update_yaxes(
        gridcolor="#E2E0EF",
        color="#25283D",
        tickfont=dict(color="#25283D", size=13),
        title_font=dict(color="#25283D")
    )

    return fig


def empty_state(message): st.info(message)

# --------------------------- LOGIN ---------------------------
if "logged_in_user" not in st.session_state: st.session_state.logged_in_user = None
if st.session_state.logged_in_user is None:
    st.markdown("<div style='text-align:center;padding:28px 0 8px'><div style='font-size:48px'>💎</div><h1 style='font-size:42px;margin:0'>FINORA</h1><p style='color:#777894'>Your money. Your intelligence.</p></div>", unsafe_allow_html=True)
    left, center, right = st.columns([1,1.2,1])
    with center:
        tab_login, tab_register = st.tabs(["Welcome back", "Create account"])
        with tab_login:
            with st.form("login_form"):
                u = st.text_input("Username")
                p = st.text_input("Password", type="password")
                submit = st.form_submit_button("Login to FINORA", use_container_width=True)
            if submit:
                if login(u,p):
                    st.session_state.logged_in_user = u.strip().lower(); st.rerun()
                else: st.error("Invalid username or password.")
        with tab_register:
            with st.form("register_form"):
                nu = st.text_input("Choose a username")
                npw = st.text_input("Create password (8+ characters)", type="password")
                cpw = st.text_input("Confirm password", type="password")
                create = st.form_submit_button("Create my account", use_container_width=True)
            if create:
                if npw != cpw: st.error("Passwords do not match.")
                else:
                    ok,msg = register(nu,npw)
                    if ok: st.success(msg)
                    else: st.error(msg)
    st.stop()

current_user = st.session_state.logged_in_user
init_user_db(current_user)
user_df = load_user_data(current_user)

# --------------------------- SIDEBAR NAV ---------------------------
st.sidebar.markdown("<div style='font-size:28px;font-weight:800;font-family:Space Grotesk'>💎 FINORA</div><div style='font-size:10px;letter-spacing:1.2px;opacity:.8'>FINANCE INTELLIGENCE SUITE</div>", unsafe_allow_html=True)
st.sidebar.divider()
st.sidebar.markdown(f"**Signed in as**  `{current_user}`")
workspace = st.sidebar.radio("WORKSPACE", ["Dataset Intelligence", "My Personal Finance"], index=0)
st.sidebar.divider()
if workspace == "Dataset Intelligence":
    page = st.sidebar.radio("DATASET EXPLORER", ["Dataset Overview", "Data Quality", "Category Analysis", "Monthly Trends", "Income vs Expenses", "Payment & Weekday Analysis", "Currency Analysis", "Expense Forecast", "Unusual Transactions", "Dataset Budget Analysis"])
else:
    page = st.sidebar.radio("MY FINANCE", ["Personal Dashboard", "Add Income / Expense", "Transaction History", "Spending Analytics", "Income vs Expense", "Budget Planner", "Savings Tracker", "Spending Alerts", "Personal Forecast", "Financial Health", "Download Reports", "Account Settings"])
st.sidebar.divider()
st.sidebar.caption("Your personal workspace is stored separately from the Kaggle dataset.")
if st.sidebar.button("Log out", use_container_width=True):
    st.session_state.logged_in_user = None; st.rerun()

# --------------------------- LOAD KAGGLE DATA ONLY ---------------------------
@st.cache_data(show_spinner=False)
def load_kaggle_data(path, modified):
    df = pd.read_csv(path)
    if "date" in df: df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for col in ["amount_inr", "amount_value"]:
        if col in df: df[col] = pd.to_numeric(df[col], errors="coerce")
    return df

kaggle_df = pd.DataFrame()
if DATA_PATH.exists():
    kaggle_df = load_kaggle_data(str(DATA_PATH), DATA_PATH.stat().st_mtime)
    if "amount_inr" not in kaggle_df: kaggle_df["amount_inr"] = np.nan
    if "data_quality_flag" not in kaggle_df: kaggle_df["data_quality_flag"] = "Unknown"
    if "currency" not in kaggle_df: kaggle_df["currency"] = "Unknown"
    if "transaction_type" not in kaggle_df: kaggle_df["transaction_type"] = "unknown"
    if "category" not in kaggle_df: kaggle_df["category"] = "Unknown"
    if "date" not in kaggle_df: kaggle_df["date"] = pd.NaT
    kaggle_valid = kaggle_df[(kaggle_df["currency"].astype(str).str.upper()=="INR") & (kaggle_df["data_quality_flag"].astype(str).str.lower()=="valid") & kaggle_df["amount_inr"].notna() & (kaggle_df["amount_inr"]>0)].copy()
else:
    kaggle_valid = pd.DataFrame()

# =========================== DATASET INTELLIGENCE ===========================
if workspace == "Dataset Intelligence":
    if not DATA_PATH.exists():
        hero("Dataset Intelligence", "Explore the cleaned Kaggle finance dataset independently.")
        st.error("Dataset file not found. Place cleaned_transactions.csv inside the reports folder.")
        st.code("FINORA/\n  app.py\n  reports/cleaned_transactions.csv\n  models/")
        st.stop()
    d = kaggle_valid
    exp = d[d["transaction_type"].astype(str).str.lower().str.contains("expense", na=False)].copy()
    inc = d[d["transaction_type"].astype(str).str.lower().str.contains("income", na=False)].copy()
    if page == "Dataset Overview":
        hero("Dataset Intelligence", "A dedicated analytical workspace for the BudgetWise Kaggle dataset.", "KAGGLE DATASET • NOT PERSONAL DATA")
        c=st.columns(4)
        metrics=[("RAW RECORDS",f"{len(kaggle_df):,}","All cleaned rows","purple"),("VALID INR RECORDS",f"{len(d):,}","Used in INR analysis","cyan"),("TOTAL INCOME",money(inc.amount_inr.sum()),"Valid INR income","lime"),("TOTAL EXPENSES",money(exp.amount_inr.sum()),"Valid INR expenses","pink")]
        for col,(a,b,cx,co) in zip(c,metrics):
            with col:kpi(a,b,cx,co)
        st.subheader("Dataset snapshot")
        l,r=st.columns(2)
        with l: st.dataframe(kaggle_df.head(12),use_container_width=True,hide_index=True)
        with r:
            type_counts=kaggle_df.transaction_type.astype(str).str.title().value_counts().rename_axis("Transaction type").reset_index(name="Records")
            st.plotly_chart(chart_layout(px.pie(type_counts,names="Transaction type",values="Records",hole=.55,color_discrete_sequence=["#7657F6","#21C7D9","#F36AA8","#B8E65A"])),use_container_width=True)
        st.caption("Only valid INR records are used for rupee-based totals. Dataset aggregates do not represent one individual's finances.")
    elif page == "Data Quality":
        hero("Data Quality Studio", "Inspect missing values, currency coverage and validation flags.")
        c=st.columns(3)
        c[0].metric("Rows",f"{len(kaggle_df):,}"); c[1].metric("Columns",len(kaggle_df.columns)); c[2].metric("Valid INR rows",f"{len(d):,}")
        quality=kaggle_df.data_quality_flag.fillna("Missing").value_counts().rename_axis("Quality flag").reset_index(name="Rows")
        l,r=st.columns(2)
        with l: st.plotly_chart(chart_layout(px.bar(quality,x="Quality flag",y="Rows",color="Quality flag",color_discrete_sequence=["#7657F6","#21C7D9","#F36AA8","#B8E65A"])),use_container_width=True)
        with r:
            missing=(kaggle_df.isna().sum().rename("Missing values").reset_index().rename(columns={"index":"Column"})).sort_values("Missing values",ascending=False)
            st.dataframe(missing,use_container_width=True,hide_index=True)
        st.subheader("Currency distribution")
        cur=kaggle_df.currency.fillna("Missing").value_counts().rename_axis("Currency").reset_index(name="Records")
        st.plotly_chart(chart_layout(px.bar(cur,x="Currency",y="Records",color="Currency",color_discrete_sequence=["#7657F6","#21C7D9","#F36AA8"])),use_container_width=True)
    elif page == "Category Analysis":
        hero("Category Analysis", "Understand where valid INR expenses are concentrated.")
        if exp.empty: empty_state("No valid INR expense rows are available.")
        else:
            cat=exp.groupby("category",as_index=False).amount_inr.sum().sort_values("amount_inr",ascending=False)
            a,b=st.columns([1.2,1]);
            with a: st.plotly_chart(chart_layout(px.bar(cat,x="category",y="amount_inr",color="category",color_discrete_sequence=px.colors.qualitative.Bold)),use_container_width=True)
            with b: st.plotly_chart(chart_layout(px.pie(cat,names="category",values="amount_inr",hole=.52,color_discrete_sequence=px.colors.qualitative.Bold)),use_container_width=True)
            st.dataframe(cat.rename(columns={"amount_inr":"Total expense (INR)"}),use_container_width=True,hide_index=True)
    elif page == "Monthly Trends":
        hero("Monthly Spending Trends", "Track how dataset expenditure changes over time.")
        if exp.empty: empty_state("No valid INR expenses available.")
        else:
            monthly=exp.set_index("date").resample("MS").amount_inr.sum().reset_index()
            st.plotly_chart(chart_layout(px.area(monthly,x="date",y="amount_inr",markers=True,color_discrete_sequence=["#7657F6"]),420),use_container_width=True)
            monthly["month"]=monthly.date.dt.strftime("%b %Y")
            st.dataframe(monthly[["month","amount_inr"]].rename(columns={"amount_inr":"Expenses (INR)"}),use_container_width=True,hide_index=True)
    elif page == "Income vs Expenses":
        hero("Income vs Expenses", "Compare aggregate valid INR income and expenditure in the Kaggle dataset.")
        summary=pd.DataFrame({"Type":["Income","Expenses"],"Amount":[inc.amount_inr.sum(),exp.amount_inr.sum()]})
        a,b,c=st.columns(3); a.metric("Income",money(summary.iloc[0,1])); b.metric("Expenses",money(summary.iloc[1,1])); c.metric("Net difference",money(summary.iloc[0,1]-summary.iloc[1,1]))
        st.plotly_chart(chart_layout(px.bar(summary,x="Type",y="Amount",color="Type",color_discrete_sequence=["#21C7D9","#F36AA8"])),use_container_width=True)
        if not inc.empty and inc.amount_inr.sum()>0: st.metric("Dataset savings ratio",f"{(inc.amount_inr.sum()-exp.amount_inr.sum())/inc.amount_inr.sum()*100:.1f}%")
    elif page == "Payment & Weekday Analysis":
        hero("Payment & Weekday Analysis", "Explore payment preferences and day-wise expense patterns.")
        if exp.empty: empty_state("No valid INR expenses available.")
        else:
            l,r=st.columns(2)
            if "payment_mode" in exp:
                pay=exp.groupby("payment_mode",as_index=False).amount_inr.sum()
                with l: st.plotly_chart(chart_layout(px.pie(pay,names="payment_mode",values="amount_inr",hole=.5,color_discrete_sequence=px.colors.qualitative.Bold)),use_container_width=True)
            else:
                with l: empty_state("Payment mode column unavailable.")
            exp["weekday"]=exp.date.dt.day_name()
            order=["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
            day=exp.groupby("weekday",as_index=False).amount_inr.mean(); day["weekday"]=pd.Categorical(day.weekday,categories=order,ordered=True); day=day.sort_values("weekday")
            with r: st.plotly_chart(chart_layout(px.bar(day,x="weekday",y="amount_inr",color_discrete_sequence=["#21C7D9"])),use_container_width=True)
    elif page == "Currency Analysis":
        hero("Currency Analysis", "Review currency coverage before interpreting financial amounts.")
        cur=kaggle_df.currency.fillna("Missing").value_counts().rename_axis("Currency").reset_index(name="Records")
        a,b=st.columns(2)
        with a: st.plotly_chart(chart_layout(px.pie(cur,names="Currency",values="Records",hole=.5,color_discrete_sequence=px.colors.qualitative.Bold)),use_container_width=True)
        with b: st.dataframe(cur,use_container_width=True,hide_index=True)
        st.warning("Amounts with unknown or non-INR currency are excluded from rupee-based totals; they are not converted automatically.")
    elif page == "Expense Forecast":
        hero("Monthly Expense Forecast", "Apply the saved Kaggle-trained model to the dataset's latest monthly history.")
        model_path=MODEL_DIR/"monthly_forecast_model.pkl"
        if not model_path.exists(): st.warning("Forecast model not found. Save it from your notebook to the models folder.")
        elif exp.empty: empty_state("No valid INR expense records available.")
        else:
            monthly=exp.set_index("date").resample("MS").amount_inr.sum().reset_index(); monthly.columns=["date","monthly_expense"]
            if len(monthly)<3: st.warning("At least three months of history are required.")
            else:
                model=joblib.load(model_path); vals=monthly.monthly_expense.values
                features=pd.DataFrame([{"lag_1":vals[-1],"lag_2":vals[-2],"lag_3":vals[-3],"rolling_mean":np.mean(vals[-3:])}])
                prediction=max(0,float(model.predict(features)[0])); next_month=monthly.date.iloc[-1]+pd.DateOffset(months=1)
                st.metric(f"Forecast for {next_month:%B %Y}",money(prediction))
                monthly["Type"]="Historical expense"; pred=pd.DataFrame({"date":[next_month],"monthly_expense":[prediction],"Type":["Model forecast"]})
                plot=pd.concat([monthly,pred],ignore_index=True)
                st.plotly_chart(chart_layout(px.line(plot,x="date",y="monthly_expense",color="Type",markers=True,color_discrete_map={"Historical expense":"#7657F6","Model forecast":"#F36AA8"}),420),use_container_width=True)
                st.caption("Forecast period is the month after the latest month in the dataset, not the current calendar month.")
    elif page == "Unusual Transactions":
        hero("Unusual Transaction Detection", "Review statistically unusual amounts in the Kaggle dataset.")
        model_path=MODEL_DIR/"anomaly_detection_model.pkl"
        if not model_path.exists(): st.warning("Anomaly model not found. Save it from your notebook to the models folder.")
        elif exp.empty: empty_state("No valid INR expenses available.")
        else:
            anomaly=exp.copy(); anomaly["log_amount"]=np.log1p(anomaly.amount_inr); model=joblib.load(model_path); anomaly["prediction"]=model.predict(anomaly[["log_amount"]]); unusual=anomaly[anomaly.prediction==-1].copy()
            a,b=st.columns(2); a.metric("Valid INR expenses",len(anomaly)); b.metric("Flagged as unusual",len(unusual))
            st.dataframe(unusual[[c for c in ["date","category","notes","amount_inr"] if c in unusual]].sort_values("amount_inr",ascending=False),use_container_width=True,hide_index=True)
            st.caption("These are statistical outliers, not confirmed fraud or errors.")
    elif page == "Dataset Budget Analysis":
        hero("Dataset Budget Analysis", "A historical benchmark built only from Kaggle dataset expenses.")
        if exp.empty: empty_state("No valid INR expenses available.")
        else:
            exp=exp.copy(); exp["month"]=exp.date.dt.to_period("M").astype(str)
            pivot=exp.pivot_table(index="month",columns="category",values="amount_inr",aggfunc="sum",fill_value=0).sort_index()
            suggested=pivot.tail(3).mean()*1.10; actual=pivot.iloc[-1]
            report=pd.DataFrame({"Suggested benchmark":suggested,"Latest month actual":actual}).fillna(0); report["Difference"]=report["Suggested benchmark"]-report["Latest month actual"]
            st.write(f"Latest month in dataset: **{pivot.index[-1]}**")
            st.dataframe(report.style.format("₹{:,.0f}"),use_container_width=True)
            plot=report.reset_index().rename(columns={"index":"category"})
            st.plotly_chart(chart_layout(px.bar(plot,x="category",y=["Suggested benchmark","Latest month actual"],barmode="group",color_discrete_sequence=["#7657F6","#21C7D9"])),use_container_width=True)
            st.caption("This is a dataset-level heuristic: average of up to the latest three months plus 10%, not a personal budget recommendation.")

# =========================== PERSONAL FINANCE ===========================
else:
    # All data below comes ONLY from this logged-in user's SQLite database.
    u = user_df.copy()
    if not u.empty:
        u["date"] = pd.to_datetime(u["date"], errors="coerce")
        u["amount_inr"] = pd.to_numeric(u["amount_inr"], errors="coerce")
    ue = u[u.transaction_type=="expense"].copy() if not u.empty else pd.DataFrame(columns=["date","category","amount_inr","payment_mode","notes"])
    ui = u[u.transaction_type=="income"].copy() if not u.empty else pd.DataFrame(columns=["date","category","amount_inr"])
    total_i=float(ui.amount_inr.sum()) if not ui.empty else 0.0
    total_e=float(ue.amount_inr.sum()) if not ue.empty else 0.0
    balance=total_i-total_e

    if page == "Personal Dashboard":
        hero(f"Welcome back, {current_user.title()}!", "Your personal money dashboard — only your own transactions appear here.", "MY PRIVATE FINANCE SPACE")
        cols=st.columns(4)
        vals=[("TOTAL INCOME",money(total_i),"Your recorded income","cyan"),("TOTAL EXPENSES",money(total_e),"Your recorded expenses","pink"),("NET BALANCE",money(balance),"Income minus expenses","purple"),("TRANSACTIONS",f"{len(u):,}","Your saved entries","lime")]
        for col,(a,b,cx,co) in zip(cols,vals):
            with col:kpi(a,b,cx,co)
        st.subheader("Your monthly money flow")
        if u.empty: empty_state("Start by adding your first income or expense transaction.")
        else:
            monthly=u.dropna(subset=["date"]).assign(month=lambda x:x.date.dt.to_period("M").astype(str)).pivot_table(index="month",columns="transaction_type",values="amount_inr",aggfunc="sum",fill_value=0).reset_index()
            for col in ["income","expense"]:
                if col not in monthly: monthly[col]=0
            st.plotly_chart(chart_layout(px.bar(monthly,x="month",y=["income","expense"],barmode="group",color_discrete_map={"income":"#21C7D9","expense":"#F36AA8"}),390),use_container_width=True)
            l,r=st.columns(2)
            with l:
                st.markdown("#### Expense split")
                if ue.empty: empty_state("No expenses recorded yet.")
                else:
                    cat=ue.groupby("category",as_index=False).amount_inr.sum()
                    st.plotly_chart(chart_layout(px.pie(cat,names="category",values="amount_inr",hole=.55,color_discrete_sequence=px.colors.qualitative.Bold),300),use_container_width=True)
            with r:
                st.markdown("#### Recent activity")
                st.dataframe(u.head(7)[["date","transaction_type","category","amount_inr"]],use_container_width=True,hide_index=True)
    elif page == "Add Income / Expense":
        hero("Add a Transaction", "Record your income or spending. It is saved only in your account's database.")
        with st.form("personal_transaction_form",clear_on_submit=True):
            c1,c2=st.columns(2)
            with c1:
                typ=st.selectbox("Transaction type",["expense","income"])
                amount=st.number_input("Amount (₹)",min_value=1.0,value=500.0,step=50.0)
                txdate=st.date_input("Date",value=date.today())
            with c2:
                categories=["Food","Rent","Travel","Utilities","Entertainment","Education","Health","Shopping","Savings","Salary","Freelance","Bonus","Investment","Other"]
                category=st.selectbox("Category",categories)
                mode=st.selectbox("Payment mode",["UPI","Cash","Card","Bank Transfer","Other"])
                location=st.text_input("Location (optional)")
            notes=st.text_input("Description (optional)",placeholder="e.g. groceries, monthly salary")
            save=st.form_submit_button("Save transaction",use_container_width=True)
        if save:
            add_user_transaction(current_user,(str(uuid.uuid4()),str(txdate),typ,category,float(amount),mode,location.strip(),notes.strip()))
            st.success("Saved to your personal database."); st.rerun()
        st.caption("Personal records are not appended to the Kaggle CSV or used in Dataset Intelligence.")
    elif page == "Transaction History":
        hero("Your Transaction History", "Search, filter, export or delete your own entries.")
        if u.empty: empty_state("No transactions yet. Add your first transaction to begin.")
        else:
            c1,c2=st.columns(2); query=c1.text_input("Search category or description"); typ=c2.selectbox("Type",["All","income","expense"])
            filtered=u.copy()
            if query: filtered=filtered[filtered.category.astype(str).str.contains(query,case=False,na=False)|filtered.notes.astype(str).str.contains(query,case=False,na=False)]
            if typ!="All": filtered=filtered[filtered.transaction_type==typ]
            st.dataframe(filtered[["date","transaction_type","category","amount_inr","payment_mode","location","notes"]],use_container_width=True,hide_index=True)
            st.download_button("Download my transactions (CSV)",filtered.to_csv(index=False).encode(),"my_finora_transactions.csv","text/csv")
            st.markdown("#### Delete a transaction")
            choices={f"{row.date:%d %b %Y} · {row.category} · {money(row.amount_inr)} · {row.transaction_type}":row.transaction_id for row in filtered.itertuples()}
            if choices:
                selected=st.selectbox("Select entry",list(choices.keys()))
                if st.button("Delete selected transaction"):
                    delete_user_transaction(current_user,choices[selected]); st.success("Transaction deleted."); st.rerun()
    elif page == "Spending Analytics":
        hero("Personal Spending Analytics", "Explore your own category, payment and monthly spending patterns.")
        if ue.empty: empty_state("Add expense transactions to unlock personal analytics.")
        else:
            c1,c2=st.columns(2); cat=ue.groupby("category",as_index=False).amount_inr.sum().sort_values("amount_inr",ascending=False)
            with c1: st.plotly_chart(chart_layout(px.bar(cat,x="category",y="amount_inr",color="category",color_discrete_sequence=px.colors.qualitative.Bold)),use_container_width=True)
            with c2:
                pay=ue.groupby("payment_mode",as_index=False).amount_inr.sum()
                st.plotly_chart(chart_layout(px.pie(pay,names="payment_mode",values="amount_inr",hole=.5,color_discrete_sequence=px.colors.qualitative.Bold)),use_container_width=True)
            monthly=ue.dropna(subset=["date"]).assign(month=lambda x:x.date.dt.to_period("M").astype(str)).groupby("month",as_index=False).amount_inr.sum()
            st.plotly_chart(chart_layout(px.line(monthly,x="month",y="amount_inr",markers=True,color_discrete_sequence=["#7657F6"])),use_container_width=True)
    elif page == "Income vs Expense":
        hero("Income vs Expense", "A clear comparison based only on your own recorded transactions.")
        a,b,c=st.columns(3); a.metric("Income",money(total_i)); b.metric("Expenses",money(total_e)); c.metric("Net balance",money(balance))
        summary=pd.DataFrame({"Type":["Income","Expenses"],"Amount":[total_i,total_e]})
        st.plotly_chart(chart_layout(px.bar(summary,x="Type",y="Amount",color="Type",color_discrete_map={"Income":"#21C7D9","Expenses":"#F36AA8"})),use_container_width=True)
        if total_i>0: st.metric("Savings rate",f"{balance/total_i*100:.1f}%")
        else: st.info("Add income transactions to calculate a savings rate.")
    elif page == "Budget Planner":
        hero("Personal Budget Planner", "Set monthly category limits and compare them with your actual spending.")
        if ue.empty: empty_state("Add expenses before planning your budget.")
        else:
            categories=sorted(ue.category.dropna().unique().tolist())
            with st.form("budget_form"):
                month_options=sorted(ue.date.dropna().dt.to_period("M").astype(str).unique().tolist())
                selected_month=st.selectbox("Month",month_options,index=len(month_options)-1)
                budget_category=st.selectbox("Category",categories)
                budget_limit=st.number_input("Monthly budget (₹)",min_value=1.0,value=5000.0,step=500.0)
                set_budget=st.form_submit_button("Check budget")
            if set_budget: st.session_state["budget_check"]=(selected_month,budget_category,budget_limit)
            if "budget_check" in st.session_state:
                m,catg,lim=st.session_state["budget_check"]
                actual=ue[ue.date.dt.to_period("M").astype(str).eq(m)&ue.category.eq(catg)].amount_inr.sum()
                used=actual/lim*100
                a,b=st.columns(2); a.metric("Spent",money(actual)); b.metric("Budget used",f"{used:.1f}%")
                st.progress(min(used/100,1.0))
                if actual>lim: st.error(f"You are over budget by {money(actual-lim)}.")
                else: st.success(f"You have {money(lim-actual)} remaining in this category.")
            st.caption("Budget limits are entered for this session; transaction history remains stored in your private user database.")
    elif page == "Savings Tracker":
        hero("Savings Tracker", "Monitor the difference between your recorded income and expenses.")
        a,b,c=st.columns(3); a.metric("Income",money(total_i)); b.metric("Expenses",money(total_e)); c.metric("Net savings",money(balance))
        if total_i>0:
            rate=balance/total_i*100; st.metric("Savings rate",f"{rate:.1f}%")
            st.progress(min(max(rate,0)/100,1.0))
            st.caption("Savings rate = (income − expenses) ÷ income. A negative balance means expenses exceed recorded income.")
        else: st.info("Add income records to start tracking your savings rate.")
    elif page == "Spending Alerts":
        hero("Spending Alerts", "Flag unusually large personal expenses for your review.")
        if len(ue)<4: empty_state("Add at least four expense transactions to calculate a basic outlier range.")
        else:
            q1=ue.amount_inr.quantile(.25); q3=ue.amount_inr.quantile(.75); upper=q3+1.5*(q3-q1)
            unusual=ue[ue.amount_inr>upper].sort_values("amount_inr",ascending=False)
            a,b=st.columns(2); a.metric("Expenses checked",len(ue)); b.metric("Flagged entries",len(unusual))
            if unusual.empty: st.success("No expenses crossed the current IQR outlier threshold.")
            else: st.dataframe(unusual[["date","category","amount_inr","notes"]],use_container_width=True,hide_index=True)
            st.caption(f"Rule: amount > Q3 + 1.5 × IQR (threshold {money(upper)}). This is a statistical alert, not fraud detection.")
    elif page == "Personal Forecast":
        hero("Personal Expense Forecast", "A simple personal trend estimate based on your own recent monthly expenses.")
        if ue.empty: empty_state("Add expenses to build a personal monthly trend.")
        else:
            monthly=ue.dropna(subset=["date"]).set_index("date").resample("MS").amount_inr.sum().reset_index()
            if len(monthly)<2: st.info("Record expenses across at least two months to estimate a trend.")
            else:
                forecast=float(monthly.amount_inr.tail(3).mean()); next_month=monthly.date.iloc[-1]+pd.DateOffset(months=1)
                st.metric(f"Indicative estimate for {next_month:%B %Y}",money(forecast))
                monthly["Series"]="Recorded expenses"; future=pd.DataFrame({"date":[next_month],"amount_inr":[forecast],"Series":["3-month average estimate"]})
                st.plotly_chart(chart_layout(px.line(pd.concat([monthly,future]),x="date",y="amount_inr",color="Series",markers=True,color_discrete_map={"Recorded expenses":"#7657F6","3-month average estimate":"#F36AA8"})),use_container_width=True)
                st.caption("This is a simple 3-month average, not the Kaggle-trained ML model and not a guaranteed prediction.")
    elif page == "Financial Health":
        hero("Financial Health Snapshot", "A descriptive snapshot calculated from your recorded transactions.")
        if u.empty: empty_state("Add income and expense entries to calculate your snapshot.")
        else:
            savings_rate=(balance/total_i*100) if total_i>0 else None
            a,b,c=st.columns(3); a.metric("Net cash flow",money(balance)); b.metric("Expense / income",f"{total_e/total_i*100:.1f}%" if total_i>0 else "—"); c.metric("Savings rate",f"{savings_rate:.1f}%" if savings_rate is not None else "—")
            if balance<0: st.warning("Your recorded expenses exceed your recorded income.")
            elif total_i==0: st.info("Add income to complete this snapshot.")
            else: st.success("Your recorded income currently exceeds your recorded expenses.")
            st.caption("This is an educational summary, not a credit score or professional financial assessment.")
    elif page == "Download Reports":
        hero("Download Your Reports", "Export only your own transactions and personal summaries.")
        if u.empty: empty_state("No personal transactions to export yet.")
        else:
            st.download_button("Download transaction history (CSV)",u.to_csv(index=False).encode(),"finora_my_transactions.csv","text/csv",use_container_width=True)
            summary=pd.DataFrame({"Metric":["Total income","Total expenses","Net balance","Transaction count"],"Value":[total_i,total_e,balance,len(u)]})
            st.download_button("Download personal summary (CSV)",summary.to_csv(index=False).encode(),"finora_my_summary.csv","text/csv",use_container_width=True)
            st.dataframe(summary,use_container_width=True,hide_index=True)
    elif page == "Account Settings":
        hero("Account Settings", "Manage your FINORA session and understand where your records live.")
        st.write(f"**Username:** {current_user}")
        st.write(f"**Personal database:** `user_databases/{user_db_path(current_user).name}`")
        st.write(f"**Saved transactions:** {len(u)}")
        st.info("Each account has a separate SQLite database file. The Kaggle dataset is read separately and is never merged with personal records.")
        st.warning("This is a local prototype. SQLite files are not encrypted at rest. Do not deploy publicly with real financial data without HTTPS, hardened authentication, encrypted storage, backups and server-side access controls.")

st.divider()
st.markdown("<div style='text-align:center;color:#8887A5;font-size:12px'>💎 FINORA · AI-Powered Personal Finance Intelligence · Python · Pandas · Plotly · Streamlit · SQLite</div>",unsafe_allow_html=True)
