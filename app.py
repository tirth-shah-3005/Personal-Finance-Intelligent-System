import os, re, sqlite3, hashlib, secrets, hmac, uuid
from pathlib import Path
from datetime import date

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
from io import BytesIO
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
import tempfile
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

/* Chart tooltips: white text on a dark box */
.stApp .js-plotly-plot .hoverlayer text,
.stApp .js-plotly-plot .hoverlayer tspan {
    fill: #FFFFFF !important;
    color: #FFFFFF !important;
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
        con.execute("""
            CREATE TABLE IF NOT EXISTS users (
                username TEXT PRIMARY KEY,
                salt TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)

        columns = [
            row[1] for row in
            con.execute("PRAGMA table_info(users)").fetchall()
        ]

        if "created_at" not in columns:
            con.execute(
                "ALTER TABLE users ADD COLUMN created_at TEXT"
            )

            con.execute("""
                UPDATE users
                SET created_at = CURRENT_TIMESTAMP
                WHERE created_at IS NULL
            """)

def password_hash(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 310000).hex()

def register(username, password):
    username = username.strip().lower()
    if not re.fullmatch(r"[a-z0-9_]{3,30}", username): return False, "Use 3-30 letters, numbers or underscores."
    if len(password) < 8: return False, "Use a password with at least 8 characters."
    salt = secrets.token_hex(16)
    try:
        with connect(AUTH_DB) as con:
            con.execute("INSERT INTO users (username, salt, password_hash) VALUES (?,?,?)", (username, salt, password_hash(password, salt)))
        init_user_db(username)
        return True, "Account created. You can now log in."
    except sqlite3.IntegrityError:
        return False, "That username is already registered."

def login(username, password):
    with connect(AUTH_DB) as con:
        row = con.execute("SELECT salt,password_hash FROM users WHERE username=?", (username.strip().lower(),)).fetchone()
    return bool(row and hmac.compare_digest(password_hash(password, row[0]), row[1]))
def change_user_password(username, current_password, new_password):
    username = username.strip().lower()

    if len(new_password) < 8:
        return False, "New password must contain at least 8 characters."

    if current_password == new_password:
        return False, "New password must be different from your current password."

    with connect(AUTH_DB) as con:
        row = con.execute(
            "SELECT salt, password_hash FROM users WHERE username=?",
            (username,)
        ).fetchone()

        if not row:
            return False, "Account not found."

        current_hash = password_hash(current_password, row[0])

        if not hmac.compare_digest(current_hash, row[1]):
            return False, "Current password is incorrect."

        new_salt = secrets.token_hex(16)
        new_hash = password_hash(new_password, new_salt)

        con.execute(
            """
            UPDATE users
            SET salt=?, password_hash=?
            WHERE username=?
            """,
            (new_salt, new_hash, username)
        )

    return True, "Password updated successfully."
def user_db_path(username):
    safe_id = hashlib.sha256(username.encode()).hexdigest()[:24]
    return USER_DB_DIR / f"user_{safe_id}.db"


def init_user_db(username):
    with connect(user_db_path(username)) as con:

        # Personal transactions
        con.execute("""CREATE TABLE IF NOT EXISTS transactions (
            transaction_id TEXT PRIMARY KEY,
            date TEXT NOT NULL,
            transaction_type TEXT NOT NULL
                CHECK(transaction_type IN ('income','expense')),
            category TEXT NOT NULL,
            amount_inr REAL NOT NULL CHECK(amount_inr > 0),
            payment_mode TEXT,
            location TEXT,
            notes TEXT
        )""")


        con.execute("""CREATE TABLE IF NOT EXISTS budgets (
            budget_id INTEGER PRIMARY KEY AUTOINCREMENT,
            month TEXT NOT NULL,
            category TEXT NOT NULL,
            budget_limit REAL NOT NULL CHECK(budget_limit > 0),
            UNIQUE(month, category)
        )""")


        # Overall monthly budgets
        con.execute("""CREATE TABLE IF NOT EXISTS monthly_budgets (
            month TEXT PRIMARY KEY,
            amount REAL NOT NULL CHECK(amount > 0)
        )""")

        # Category-wise monthly budgets
        con.execute("""CREATE TABLE IF NOT EXISTS category_budgets (
            month TEXT NOT NULL,
            category TEXT NOT NULL,
            amount REAL NOT NULL CHECK(amount > 0),
            PRIMARY KEY (month, category)
        )""")


def load_user_data(username):
    init_user_db(username)
    with connect(user_db_path(username)) as con:
        df = pd.read_sql_query("SELECT * FROM transactions ORDER BY date DESC", con)
    if not df.empty: df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df


def validate_finora_backup(uploaded_file):

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=".db",
            delete=False
        ) as temp_file:

            temp_file.write(uploaded_file.getvalue())
            temp_path = temp_file.name

        # Open and close the SQLite connection explicitly
        con = connect(temp_path)

        try:
            integrity = con.execute(
                "PRAGMA integrity_check"
            ).fetchone()[0]

            tables = {
                row[0]
                for row in con.execute("""
                    SELECT name
                    FROM sqlite_master
                    WHERE type='table'
                """).fetchall()
            }

            required_tables = {
                "transactions",
                "budgets",
                "monthly_budgets",
                "category_budgets"
            }

            if integrity != "ok":
                return False

            if not required_tables.issubset(tables):
                return False

            return True

        finally:
            con.close()

    except Exception as e:
        print("Backup validation error:", e)
        return False

    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except PermissionError:
                pass


def generate_account_pdf(username, stats, created_at):
    buffer = BytesIO()

    pdf = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4

    y = height - 70

    pdf.setFont("Helvetica-Bold", 22)
    pdf.drawString(50, y, "FINORA - Account Summary")

    y -= 45
    pdf.setFont("Helvetica", 11)
    pdf.drawString(50, y, f"Username: {username}")

    y -= 25
    pdf.drawString(50, y, f"Member since: {created_at}")

    labels = [
        "Income Transactions",
        "Expense Transactions",
        "Total Income",
        "Total Expenses"
    ]

    y -= 50
    pdf.setFont("Helvetica-Bold", 14)
    pdf.drawString(50, y, "Financial Statistics")

    y -= 30
    pdf.setFont("Helvetica", 11)

    for label, value in zip(labels, stats):
        pdf.drawString(50, y, f"{label}: {value}")
        y -= 25

    pdf.setFont("Helvetica-Oblique", 9)
    pdf.drawString(50, 50, "Generated by FINORA | Personal Finance Intelligence")

    pdf.save()
    buffer.seek(0)

    return buffer.getvalue()
def add_user_transaction(username, values):
    with connect(user_db_path(username)) as con:
        con.execute("INSERT INTO transactions VALUES (?,?,?,?,?,?,?,?)", values)

def delete_user_transaction(username, transaction_id):
    with connect(user_db_path(username)) as con:
        con.execute("DELETE FROM transactions WHERE transaction_id=?", (transaction_id,))

init_auth()

# Save overall monthly budget
def save_monthly_budget(username, month, amount):
    init_user_db(username)

    with connect(user_db_path(username)) as con:
        con.execute(
            """INSERT OR REPLACE INTO monthly_budgets
            (month, amount) VALUES (?, ?)""",
            (month, amount)
        )


# Save category-wise budget
def save_category_budget(username, month, category, amount):
    init_user_db(username)

    with connect(user_db_path(username)) as con:
        con.execute(
            """INSERT OR REPLACE INTO category_budgets
            (month, category, amount) VALUES (?, ?, ?)""",
            (month, category, amount)
        )


# Load saved budgets
def load_budgets(username):
    init_user_db(username)

    with connect(user_db_path(username)) as con:
        monthly = pd.read_sql_query(
            "SELECT month, amount FROM monthly_budgets",
            con
        )

        category = pd.read_sql_query(
            "SELECT month, category, amount FROM category_budgets",
            con
        )

    monthly_budgets = dict(
        zip(monthly["month"], monthly["amount"])
    )

    category_budgets = {
        (row["month"], row["category"]): row["amount"]
        for _, row in category.iterrows()
    }

    return monthly_budgets, category_budgets

# --------------------------- COMMON HELPERS ---------------------------
def money(value): return f"₹{float(value):,.0f}"

def hero(title, subtitle, tag="FINORA"):
    st.markdown(f'<div class="hero"><div style="font-size:11px;font-weight:800;letter-spacing:1.5px;opacity:.85">{tag}</div><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)

def kpi(label, value, hint, colour="purple"):
    st.markdown(f'<div class="kpi card-{colour}"><div class="label">{label}</div><div class="value">{value}</div><div class="hint">{hint}</div></div>', unsafe_allow_html=True)

def chart_layout(fig, height=360):
    fig.update_layout(
        template="plotly_white",
        hoverlabel=dict(bgcolor="#25283D", font=dict(color="#FFFFFF")),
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
                submit = st.form_submit_button("Login to FINORA", width="stretch")
            if submit:
                if login(u,p):
                    st.session_state.logged_in_user = u.strip().lower(); st.rerun()
                else: st.error("Invalid username or password.")
        with tab_register:
            with st.form("register_form"):
                nu = st.text_input("Choose a username")
                npw = st.text_input("Create password (8+ characters)", type="password")
                cpw = st.text_input("Confirm password", type="password")
                create = st.form_submit_button("Create my account", width="stretch")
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
username = st.session_state.logged_in_user
# --------------------------- SIDEBAR NAV ---------------------------
st.sidebar.markdown("<div style='font-size:28px;font-weight:800;font-family:Space Grotesk'>💎 FINORA</div><div style='font-size:10px;letter-spacing:1.2px;opacity:.8'>FINANCE INTELLIGENCE SUITE</div>", unsafe_allow_html=True)
st.sidebar.divider()
st.sidebar.markdown(f"**Signed in as**  `{current_user}`")
workspace = st.sidebar.radio("WORKSPACE", ["Dataset Intelligence", "My Personal Finance"], index=0)
st.sidebar.divider()
if workspace == "Dataset Intelligence":
    page = st.sidebar.radio("DATASET EXPLORER", ["Dataset Overview", "Data Quality", "Category Analysis", "Monthly Trends", "Income vs Expenses", "Payment & Weekday Analysis", "Currency Analysis", "Expense Forecast", "Unusual Transactions", "Dataset Budget Analysis"])
else:
    page = st.sidebar.radio("MY FINANCE", ["Personal Dashboard", "Add Income / Expense", "Transaction History", "Spending Analytics", "Income vs Expense", "Budget Planner", "Savings Tracker", "Spending Alerts", "Personal Forecast","Financial Insights", "Expense Comparison", "Financial Health", "Money Lessons", "Download Reports", "Account Settings"])
st.sidebar.divider()
st.sidebar.caption("Your personal workspace is stored separately from the Kaggle dataset.")
if st.sidebar.button("Log out", width="stretch"):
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
        with l: st.dataframe(kaggle_df.head(12),width="stretch",hide_index=True)
        with r:
            type_counts=kaggle_df.transaction_type.astype(str).str.title().value_counts().rename_axis("Transaction type").reset_index(name="Records")
            st.plotly_chart(chart_layout(px.pie(type_counts,names="Transaction type",values="Records",hole=.55,color_discrete_sequence=["#7657F6","#21C7D9","#F36AA8","#B8E65A"])),width="stretch")
        st.caption("Only valid INR records are used for rupee-based totals. Dataset aggregates do not represent one individual's finances.")
    elif page == "Data Quality":
        hero("Data Quality Studio", "Inspect missing values, currency coverage and validation flags.")
        c=st.columns(3)
        c[0].metric("Rows",f"{len(kaggle_df):,}"); c[1].metric("Columns",len(kaggle_df.columns)); c[2].metric("Valid INR rows",f"{len(d):,}")
        quality=kaggle_df.data_quality_flag.fillna("Missing").value_counts().rename_axis("Quality flag").reset_index(name="Rows")
        l,r=st.columns(2)
        with l: st.plotly_chart(chart_layout(px.bar(quality,x="Quality flag",y="Rows",color="Quality flag",color_discrete_sequence=["#7657F6","#21C7D9","#F36AA8","#B8E65A"])),width="stretch")
        with r:
            missing=(kaggle_df.isna().sum().rename("Missing values").reset_index().rename(columns={"index":"Column"})).sort_values("Missing values",ascending=False)
            st.dataframe(missing,width="stretch",hide_index=True)
        st.subheader("Currency distribution")
        cur=kaggle_df.currency.fillna("Missing").value_counts().rename_axis("Currency").reset_index(name="Records")
        st.plotly_chart(chart_layout(px.bar(cur,x="Currency",y="Records",color="Currency",color_discrete_sequence=["#7657F6","#21C7D9","#F36AA8"])),width="stretch")
    elif page == "Category Analysis":
        hero("Category Analysis", "Understand where valid INR expenses are concentrated.")
        if exp.empty: empty_state("No valid INR expense rows are available.")
        else:
            cat=exp.groupby("category",as_index=False).amount_inr.sum().sort_values("amount_inr",ascending=False)
            a,b=st.columns([1.2,1]);
            with a: st.plotly_chart(chart_layout(px.bar(cat,x="category",y="amount_inr",color="category",color_discrete_sequence=px.colors.qualitative.Bold)),width="stretch")
            with b: st.plotly_chart(chart_layout(px.pie(cat,names="category",values="amount_inr",hole=.52,color_discrete_sequence=px.colors.qualitative.Bold)),width="stretch")
            st.dataframe(cat.rename(columns={"amount_inr":"Total expense (INR)"}),width="stretch",hide_index=True)
    elif page == "Monthly Trends":
        hero("Monthly Spending Trends", "Track how dataset expenditure changes over time.")
        if exp.empty: empty_state("No valid INR expenses available.")
        else:
            monthly=exp.set_index("date").resample("MS").amount_inr.sum().reset_index()
            st.plotly_chart(chart_layout(px.area(monthly,x="date",y="amount_inr",markers=True,color_discrete_sequence=["#7657F6"]),420),width="stretch")
            monthly["month"]=monthly.date.dt.strftime("%b %Y")
            st.dataframe(monthly[["month","amount_inr"]].rename(columns={"amount_inr":"Expenses (INR)"}),width="stretch",hide_index=True)
    elif page == "Income vs Expenses":
        hero("Income vs Expenses", "Compare aggregate valid INR income and expenditure in the Kaggle dataset.")
        summary=pd.DataFrame({"Type":["Income","Expenses"],"Amount":[inc.amount_inr.sum(),exp.amount_inr.sum()]})
        a,b,c=st.columns(3); a.metric("Income",money(summary.iloc[0,1])); b.metric("Expenses",money(summary.iloc[1,1])); c.metric("Net difference",money(summary.iloc[0,1]-summary.iloc[1,1]))
        st.plotly_chart(chart_layout(px.bar(summary,x="Type",y="Amount",color="Type",color_discrete_sequence=["#21C7D9","#F36AA8"])),width="stretch")
        if not inc.empty and inc.amount_inr.sum()>0: st.metric("Dataset savings ratio",f"{(inc.amount_inr.sum()-exp.amount_inr.sum())/inc.amount_inr.sum()*100:.1f}%")
    elif page == "Payment & Weekday Analysis":
        hero("Payment & Weekday Analysis", "Explore payment preferences and day-wise expense patterns.")
        if exp.empty: empty_state("No valid INR expenses available.")
        else:
            l,r=st.columns(2)
            if "payment_mode" in exp:
                pay=exp.groupby("payment_mode",as_index=False).amount_inr.sum()
                with l: st.plotly_chart(chart_layout(px.pie(pay,names="payment_mode",values="amount_inr",hole=.5,color_discrete_sequence=px.colors.qualitative.Bold)),width="stretch")
            else:
                with l: empty_state("Payment mode column unavailable.")
            exp["weekday"]=exp.date.dt.day_name()
            order=["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
            day=exp.groupby("weekday",as_index=False).amount_inr.mean(); day["weekday"]=pd.Categorical(day.weekday,categories=order,ordered=True); day=day.sort_values("weekday")
            with r: st.plotly_chart(chart_layout(px.bar(day,x="weekday",y="amount_inr",color_discrete_sequence=["#21C7D9"])),width="stretch")
    elif page == "Currency Analysis":
        hero("Currency Analysis", "Review currency coverage before interpreting financial amounts.")
        cur=kaggle_df.currency.fillna("Missing").value_counts().rename_axis("Currency").reset_index(name="Records")
        a,b=st.columns(2)
        with a: st.plotly_chart(chart_layout(px.pie(cur,names="Currency",values="Records",hole=.5,color_discrete_sequence=px.colors.qualitative.Bold)),width="stretch")
        with b: st.dataframe(cur,width="stretch",hide_index=True)
        st.warning("Amounts with unknown or non-INR currency are excluded from rupee-based totals; they are not converted automatically.")
    
    elif page == "Expense Forecast":
        hero(
            "Monthly Expense Forecast",
            "Forecast dataset-level expenses using user-wise spending patterns."
        )

        model_path = MODEL_DIR / "monthly_forecast_model.pkl"

        if not model_path.exists():
            st.warning("Forecast model not found in the models folder.")

        elif exp.empty:
            empty_state("No valid INR expense records available.")

        elif "user_id" not in exp.columns:
            st.error("The user_id column is required for user-wise forecasting.")

        else:
            try:
                model = joblib.load(model_path)

                forecast_data = exp.dropna(
                    subset=["user_id", "date", "amount_inr"]
                ).copy()

                forecast_data["date"] = pd.to_datetime(
                    forecast_data["date"],
                    errors="coerce"
                )

                forecast_data = forecast_data.dropna(subset=["date"])

                # Monthly total expenses for each user
                monthly_user = (
                    forecast_data
                    .groupby(["user_id", pd.Grouper(key="date", freq="MS")])
                    ["amount_inr"]
                    .sum()
                    .reset_index()
                )

                monthly_user = monthly_user.sort_values(
                    ["user_id", "date"]
                )

                latest_month = monthly_user["date"].max()

                # Common monthly timeline
                all_months = pd.date_range(
                    monthly_user["date"].min(),
                    latest_month,
                    freq="MS"
                )

                # MODEL PERFORMANCE EVALUATION
                st.divider()
                st.subheader("Model Performance Evaluation")

                st.write(
                    "Comparing Linear Regression, Random Forest and "
                    "Naive Baseline using historical monthly expenses."
                )

                from sklearn.linear_model import LinearRegression
                from sklearn.ensemble import RandomForestRegressor
                from sklearn.metrics import (
                    mean_absolute_error,
                    mean_squared_error,
                    r2_score
                )

                evaluation_records = []

                # Create lag-based features for every user
                for user_id, group in monthly_user.groupby("user_id"):

                    # Months with no records stay missing (not zero)
                    values = (
                        group.set_index("date")["amount_inr"]
                        .reindex(all_months)
                        .to_numpy(dtype=float)
                    )

                    for i in range(3, len(values)):
                        if np.isnan(values[i - 3:i + 1]).any():
                            continue

                        evaluation_records.append({
                            "user_id": user_id,
                            "target_date": all_months[i],
                            "lag_1": values[i - 1],
                            "lag_2": values[i - 2],
                            "lag_3": values[i - 3],
                            "rolling_mean": np.mean(values[i - 3:i]),
                            "actual": values[i]
                        })

                evaluation_df = pd.DataFrame(evaluation_records)

                if evaluation_df.empty:
                    st.warning(
                        "Insufficient monthly history for model evaluation."
                    )

                else:
                    feature_columns = [
                        "lag_1",
                        "lag_2",
                        "lag_3",
                        "rolling_mean"
                    ]

                    # Chronological train-test split
                    unique_dates = sorted(
                        evaluation_df["target_date"].unique()
                    )

                    split_index = int(len(unique_dates) * 0.8)

                    if split_index < 1 or split_index >= len(unique_dates):
                        st.warning(
                            "Not enough historical months for a "
                            "chronological train-test evaluation."
                        )

                    else:
                        split_date = unique_dates[split_index]

                        train_data = evaluation_df[
                            evaluation_df["target_date"] < split_date
                        ]

                        test_data = evaluation_df[
                            evaluation_df["target_date"] >= split_date
                        ]

                        if len(train_data) < 2 or len(test_data) < 2:
                            st.warning(
                                "Not enough training or testing records "
                                "to calculate reliable evaluation metrics."
                            )

                        else:
                            X_train = train_data[feature_columns]
                            y_train = train_data["actual"]

                            X_test = test_data[feature_columns]
                            y_test = test_data["actual"]

                            # Train Linear Regression
                            lr_model = LinearRegression()
                            lr_model.fit(X_train, y_train)
                            lr_predictions = lr_model.predict(X_test)

                            # Train Random Forest
                            rf_model = RandomForestRegressor(
                                n_estimators=100,
                                max_depth=3,
                                min_samples_leaf=1,
                                random_state=42
                            )

                            rf_model.fit(X_train, y_train)
                            rf_predictions = rf_model.predict(X_test)

                            # Naive baseline: next month = previous month
                            naive_predictions = X_test["lag_1"].to_numpy()

                            def calculate_metrics(actual, predicted):
                                mse = mean_squared_error(
                                    actual, predicted
                                )

                                return {
                                    "MAE": mean_absolute_error(
                                        actual, predicted
                                    ),
                                    "MSE": mse,
                                    "RMSE": np.sqrt(mse),
                                    "R2 Score": (
                                        r2_score(actual, predicted)
                                        if len(actual) >= 2
                                        and actual.nunique() > 1
                                        else np.nan
                                    )
                                }

                            results = {
                                "Linear Regression": calculate_metrics(
                                    y_test, lr_predictions
                                ),
                                "Random Forest": calculate_metrics(
                                    y_test, rf_predictions
                                ),
                                "Naive Baseline": calculate_metrics(
                                    y_test, naive_predictions
                                )
                            }

                            performance_df = pd.DataFrame(
                                results
                            ).T.reset_index()

                            performance_df.rename(
                                columns={"index": "Model"},
                                inplace=True
                            )

                            st.write(
                                f"Training records: **{len(train_data)}**"
                            )
                            st.write(
                                f"Testing records: **{len(test_data)}**"
                            )
                            st.write(
                                f"Test period starts: **{pd.Timestamp(split_date):%B %Y}**"
                            )

                            st.dataframe(
                                performance_df,
                                width="stretch",
                                hide_index=True,
                                column_config={
                                    "Model": "Model",
                                    "MAE": st.column_config.NumberColumn(
                                        "MAE",
                                        format="₹%,.2f"
                                    ),
                                    "MSE": st.column_config.NumberColumn(
                                        "MSE",
                                        format="%,.2f"
                                    ),
                                    "RMSE": st.column_config.NumberColumn(
                                        "RMSE",
                                        format="₹%,.2f"
                                    ),
                                    "R2 Score": st.column_config.NumberColumn(
                                        "R² Score",
                                        format="%.4f"
                                    )
                                }
                            )

                            st.caption(
                                "Lower MAE, MSE and RMSE indicate lower "
                                "prediction error. Higher R² indicates "
                                "better explanatory performance. A negative "
                                "R² means the model performs worse than "
                                "predicting the test-set mean."
                            )
                            best_model = performance_df.loc[
                                performance_df["MAE"].idxmin()
                            ]

                            st.success(
                                f"Best Model by MAE: {best_model['Model']} "
                                f"(MAE: {money(best_model['MAE'])})"
                            )

                            if best_model["R2 Score"] < 0:
                                st.warning(
                                    "The selected model has a negative R² score. "
                                    "Further model improvement is recommended."
                                )
                            st.subheader("Model Error Comparison")

                            error_chart = px.bar(
                                performance_df,
                                x="Model",
                                y="MAE",
                                color="Model",
                                text_auto=".2s",
                                title="Mean Absolute Error (MAE) Comparison",
                                color_discrete_sequence=[
                                    "#7657F6",
                                    "#21C7D9",
                                    "#F39C5A"
                                ]
                            )

                            error_chart.update_layout(
                                yaxis_title="Mean Absolute Error (₹)",
                                xaxis_title="",
                                showlegend=False
                            )

                            error_chart.update_yaxes(tickformat=",.0f")

                            st.plotly_chart(
                                chart_layout(error_chart, 380),
                                width="stretch"
                            )
                user_predictions = []

                # Predict separately for each user
                for user_id, group in monthly_user.groupby("user_id"):

                    # Select only the numeric expense column before reindexing
                    monthly_values = (group.set_index("date")["amount_inr"].reindex(all_months).astype(float) )

                    values = monthly_values.tail(3).to_numpy(dtype=float)

                    if len(values) < 3 or np.isnan(values).any():
                        continue

                    features = pd.DataFrame([{
                        "lag_1": values[-1],
                        "lag_2": values[-2],
                        "lag_3": values[-3],
                        "rolling_mean": np.mean(values)
                    }])

                    prediction = max(
                        0.0,
                        float(model.predict(features)[0])
                    )

                    user_predictions.append({
                        "user_id": user_id,
                        "predicted_expense": prediction
                    })

                if not user_predictions:
                    st.warning("Insufficient monthly history for forecasting.")

                else:
                    # Aggregate individual user predictions
                    forecast_df = pd.DataFrame(user_predictions)

                    total_forecast = forecast_df[
                        "predicted_expense"
                    ].sum()

                    next_month = latest_month + pd.DateOffset(months=1)

                    # History for the same users who have a forecast
                    matched = forecast_data[
                        forecast_data["user_id"].isin(forecast_df["user_id"])
                    ]
                    historical = (
                        matched
                        .groupby(pd.Grouper(key="date", freq="MS"))
                        ["amount_inr"]
                        .sum()
                        .reset_index()
                    )

                    historical.columns = [
                        "date",
                        "monthly_expense"
                    ]

                    st.write(
                        f"Latest dataset month: **{latest_month:%B %Y}**"
                    )

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Users Forecasted",
                        len(forecast_df)
                    )

                    col2.metric(
                        "Historical Monthly Expense",
                        money(historical["monthly_expense"].iloc[-1])
                    )

                    col3.metric(
                        f"Forecast for {next_month:%B %Y}",
                        money(total_forecast)
                    )

                    # Historical vs forecast chart
                    historical["Type"] = "Historical Expenses"

                    prediction_row = pd.DataFrame({
                        "date": [next_month],
                        "monthly_expense": [total_forecast],
                        "Type": ["Model Forecast"]
                    })

                    plot_data = pd.concat(
                        [historical, prediction_row],
                        ignore_index=True
                    )

                    fig = px.line(
                        plot_data,
                        x="date",
                        y="monthly_expense",
                        color="Type",
                        markers=True,
                        color_discrete_map={
                            "Historical Expenses": "#7657F6",
                            "Model Forecast": "#21C7D9"
                        }
                    )

                    fig.update_yaxes(tickformat=",.0f")

                    st.plotly_chart(
                        chart_layout(fig, 420),
                        width="stretch"
                    )

                    st.subheader("User-wise Forecast Summary")

                    st.dataframe(
                        forecast_df.sort_values(
                            "predicted_expense",
                            ascending=False
                        ),
                        width="stretch",
                        hide_index=True,
                        column_config={
                            "user_id": "User ID",
                            "predicted_expense": st.column_config.NumberColumn(
                                "Predicted Monthly Expense",
                                format="₹%,.2f"
                            )
                        }
                    )

                    st.caption(
                        "The shared model was trained on user-wise monthly "
                        "expense records. Individual predictions are "
                        "aggregated to produce the dataset-level forecast. "
                        "This is an experimental estimate, not a guarantee."
                    )

            except Exception as error:
                st.error(f"Forecast could not be generated: {error}")

    
    elif page == "Unusual Transactions":
        hero(
            "Unusual Transaction Detection",
            "Identify unusually high or low transaction amounts using machine learning."
        )

        model_path = MODEL_DIR / "anomaly_detection_model.pkl"

        if not model_path.exists():
            st.warning("Anomaly detection model not found.")

        elif exp.empty:
            empty_state("No valid INR expenses available.")

        else:
            try:
                anomaly = exp.copy()

                # Prepare model input
                anomaly["log_amount"] = np.log1p(
                    anomaly["amount_inr"].astype(float)
                )

                model = joblib.load(model_path)

                anomaly["prediction"] = model.predict(
                    anomaly[["log_amount"]]
                )

                unusual = anomaly[
                    anomaly["prediction"] == -1
                ].copy()

                unusual = unusual.sort_values(
                    "amount_inr",
                    ascending=False
                )

                total = len(anomaly)
                flagged = len(unusual)
                normal = total - flagged
                percentage = (
                    flagged / total * 100 if total else 0
                )

                # Summary metrics
                c1, c2, c3 = st.columns(3)

                c1.metric("Valid INR Expenses", f"{total:,}")
                c2.metric("Flagged as Unusual", f"{flagged:,}")
                c3.metric("Unusual Transaction Rate", f"{percentage:.2f}%")

                st.divider()

                # Category-wise analysis
                st.subheader("Unusual Transactions by Category")

                if not unusual.empty:
                    category_count = (
                        unusual["category"]
                        .fillna("Unknown")
                        .value_counts()
                        .rename_axis("Category")
                        .reset_index(name="Transactions")
                    )

                    fig = px.bar(
                        category_count,
                        x="Category",
                        y="Transactions",
                        color_discrete_sequence=["#7657F6"],
                        text_auto=True
                    )

                    fig.update_layout(
                        showlegend=False,
                        height=350,
                        xaxis_title="Expense Category",
                        yaxis_title="Number of Unusual Transactions"
                    )

                    st.plotly_chart(
                        chart_layout(fig, 350),
                        width="stretch"
                    )

                else:
                    st.success("No unusual transactions detected.")

                st.divider()

                # Detailed flagged transactions
                st.subheader("Flagged Transaction Details")

                display_columns = [
                    col for col in [
                        "user_id",
                        "date",
                        "category",
                        "notes",
                        "amount_inr"
                    ]
                    if col in unusual.columns
                ]

                display_data = unusual[display_columns].copy()

                if "date" in display_data:
                    display_data["date"] = (
                        pd.to_datetime(display_data["date"])
                        .dt.strftime("%d %b %Y")
                    )

                st.dataframe(
                    display_data,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "user_id": "User ID",
                        "date": "Transaction Date",
                        "category": "Category",
                        "notes": "Description",
                        "amount_inr": st.column_config.NumberColumn(
                            "Amount (INR)",
                            format="₹%,.2f"
                        )
                    }
                )

                # Download flagged transactions
                csv = unusual[display_columns].to_csv(index=False)

                st.download_button(
                    "Download Unusual Transactions CSV",
                    data=csv,
                    file_name="finora_unusual_transactions.csv",
                    mime="text/csv"
                )

                st.info(
                    "Isolation Forest identifies statistically unusual "
                    "transaction amounts. A flagged transaction is not "
                    "necessarily fraudulent or incorrect."
                )

            except Exception as error:
                st.error(
                    f"Anomaly detection could not be completed: {error}"
                )

    elif page == "Dataset Budget Analysis":
        hero(
            "Dataset Budget Analysis",
            "Explore historical spending patterns and category-wise budget benchmarks."
        )

        if exp.empty:
            empty_state("No valid INR expense records available.")

        else:
            # Prepare monthly category-wise expenses
            budget_data = exp.copy()
            budget_data = budget_data.dropna(subset=["date"])

            budget_data["month"] = (
                budget_data["date"].dt.to_period("M").astype(str)
            )

            budget_data["category"] = (
                budget_data["category"]
                .fillna("Unknown")
                .replace("", "Unknown")
            )

            pivot = budget_data.pivot_table(
                index="month",
                columns="category",
                values="amount_inr",
                aggfunc="sum",
                fill_value=0
            ).sort_index()

            if len(pivot) < 2:
                empty_state("Insufficient monthly expense data.")

            else:
                # Calculate benchmark using latest 3 months
                latest_month = pivot.index[-1]
                # Three months before the latest one
                recent_months = pivot.iloc[-4:-1]

                suggested = recent_months.mean() * 1.10
                actual = pivot.iloc[-1]

                report = pd.DataFrame({
                    "Suggested Benchmark": suggested,
                    "Latest Month Actual": actual
                }).fillna(0)

                report["Difference"] = (
                    report["Suggested Benchmark"]
                    - report["Latest Month Actual"]
                )

                report.index.name = "Category"
                report = report.reset_index()

                # Summary metrics
                st.write(
                    f"**Latest month in dataset:** {latest_month}"
                )

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Categories Analysed",
                    len(report)
                )

                col2.metric(
                    "Total Actual Spending",
                    money(report["Latest Month Actual"].sum())
                )

                col3.metric(
                    "Total Suggested Benchmark",
                    money(report["Suggested Benchmark"].sum())
                )

                st.divider()

                # Category-wise comparison table
                st.subheader("Category-wise Budget Comparison")

                st.dataframe(
                    report,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Category": st.column_config.TextColumn(
                            "Category"
                        ),
                        "Suggested Benchmark": st.column_config.NumberColumn(
                            "Suggested Benchmark",
                            format="₹%,.0f"
                        ),
                        "Latest Month Actual": st.column_config.NumberColumn(
                            "Latest Month Actual",
                            format="₹%,.0f"
                        ),
                        "Difference": st.column_config.NumberColumn(
                            "Difference",
                            format="₹%,.0f"
                        )
                    }
                )

                st.divider()

                # Horizontal comparison chart
                st.subheader("Suggested Benchmark vs Actual Spending")

                plot_data = report.melt(
                    id_vars="Category",
                    value_vars=[
                        "Suggested Benchmark",
                        "Latest Month Actual"
                    ],
                    var_name="Metric",
                    value_name="Amount"
                )

                fig = px.bar(
                    plot_data,
                    x="Amount",
                    y="Category",
                    color="Metric",
                    orientation="h",
                    barmode="group",
                    text_auto=",.0f",
                    color_discrete_map={
                        "Suggested Benchmark": "#7657F6",
                        "Latest Month Actual": "#21C7D9"
                    }
                )
                fig.update_xaxes(tickformat=",.0f")

                fig.update_traces(hovertemplate="<b>%{y}</b><br>Amount: ₹%{x:,.0f}<extra></extra>")
                fig.update_layout(
                    height=480,
                    xaxis_title="Amount (INR)",
                    yaxis_title="Expense Category",
                    legend_title="Comparison",
                    margin=dict(l=20, r=30, t=30, b=20)
                )

                st.plotly_chart(
                    chart_layout(fig, 480),
                    width="stretch"
                )

                st.info(
                    "Benchmark methodology: Average spending across "
                    "the three months before the latest month + 10%. "
                    "This is a dataset-level historical benchmark, "
                    "not a personalized budget recommendation."
                )

                st.caption(
                    "Unknown represents transactions without a "
                    "reliable category classification."
                )

# =========================== PERSONAL FINANCE ===========================
else:
    # All data below comes ONLY from this logged-in user's SQLite database.
    u = user_df.copy()
    u["date"] = pd.to_datetime(u["date"], errors="coerce")
    u["amount_inr"] = pd.to_numeric(u["amount_inr"], errors="coerce")
    ue = u[u.transaction_type=="expense"].copy() if not u.empty else pd.DataFrame(columns=["date","category","amount_inr","payment_mode","notes"])
    ui = u[u.transaction_type=="income"].copy() if not u.empty else pd.DataFrame(columns=["date","category","amount_inr"])
    total_i=float(ui.amount_inr.sum()) if not ui.empty else 0.0
    total_e=float(ue.amount_inr.sum()) if not ue.empty else 0.0
    balance=total_i-total_e

    
    if page == "Personal Dashboard":
        hero(
            f"Welcome back, {current_user.title()}!",
            "Your personal financial overview, spending patterns and latest activity.",
            "MY PRIVATE FINANCE SPACE"
        )

        # Current month calculations
        today = pd.Timestamp.today()
        current_month = today.to_period("M")

        month_data = u[
            u["date"].notna() &
            (u["date"].dt.to_period("M") == current_month)
        ].copy()

        month_income = month_data.loc[
            month_data["transaction_type"] == "income",
            "amount_inr"
        ].sum()

        month_expense = month_data.loc[
            month_data["transaction_type"] == "expense",
            "amount_inr"
        ].sum()

        month_balance = month_income - month_expense

        savings_rate = (
            (month_balance / month_income) * 100
            if month_income > 0 else None
        )

        # Main financial KPIs
        st.subheader("Your Financial Overview")

        cols = st.columns(4)

        values = [
            ("TOTAL INCOME", money(total_i), "All recorded income", "cyan"),
            ("TOTAL EXPENSES", money(total_e), "All recorded expenses", "pink"),
            ("NET BALANCE", money(balance), "Income minus expenses", "purple"),
            ("TRANSACTIONS", f"{len(u):,}", "Total recorded entries", "lime")
        ]

        for col, (label, value, hint, colour) in zip(cols, values):
            with col:
                kpi(label, value, hint, colour)

        st.divider()

        # Current month overview
        st.subheader(f"This Month · {today.strftime('%B %Y')}")

        c1, c2, c3 = st.columns(3)

        c1.metric("Monthly Income", money(month_income))
        c2.metric("Monthly Expenses", money(month_expense))
        c3.metric("Monthly Net Savings", money(month_balance))

        if savings_rate is not None:
            st.progress(min(max(savings_rate, 0), 100) / 100,text=f"Monthly savings rate: {savings_rate:.1f}%")
        else:
            st.info("Savings rate unavailable because no income has been recorded this month.")

        st.caption(
            "Savings rate = (Monthly income − monthly expenses) / monthly income. "
            "A negative value means expenses exceeded income."
        )

        st.divider()

        # Monthly money flow
        st.subheader("Your Monthly Money Flow")

        if u.empty:
            empty_state(
                "Start by adding your first income or expense transaction."
            )

        else:
            valid_dates = u.dropna(subset=["date"]).copy()

            if valid_dates.empty:
                st.info("No valid transaction dates available for the chart.")

            else:
                monthly = (
                    valid_dates
                    .assign(
                        month=valid_dates["date"].dt.to_period("M").astype(str)
                    )
                    .pivot_table(
                        index="month",
                        columns="transaction_type",
                        values="amount_inr",
                        aggfunc="sum",
                        fill_value=0
                    )
                    .reset_index()
                    .sort_values("month")
                )

                for col in ["income", "expense"]:
                    if col not in monthly.columns:
                        monthly[col] = 0

                fig = px.bar(
                    monthly,
                    x="month",
                    y=["income", "expense"],
                    barmode="group",
                    color_discrete_map={
                        "income": "#21C7D9",
                        "expense": "#F36AA8"
                    },
                    labels={
                        "month": "Month",
                        "value": "Amount (INR)",
                        "variable": "Transaction Type"
                    }
                )

                fig.update_yaxes(tickformat=",.0f")

                st.plotly_chart(
                    chart_layout(fig, 390),
                    width="stretch"
                )

        st.divider()

        # Expense category and recent activity
        left, right = st.columns(2)

        with left:
            st.subheader("Where Your Money Goes")

            if ue.empty:
                empty_state("No expenses recorded yet.")

            else:
                category_data = (
                    ue.groupby("category", as_index=False)["amount_inr"]
                    .sum()
                    .sort_values("amount_inr", ascending=False)
                )

                fig = px.pie(
                    category_data,
                    names="category",
                    values="amount_inr",
                    hole=0.55,
                    color_discrete_sequence=px.colors.qualitative.Bold
                )

                fig.update_traces(
                    textposition="inside",
                    textinfo="percent"
                )

                st.plotly_chart(
                    chart_layout(fig, 350),
                    width="stretch"
                )

        with right:
            st.subheader("Recent Activity")

            if u.empty:
                empty_state("No recent transactions.")

            else:
                recent = u.head(7)[
                    ["date", "transaction_type", "category", "amount_inr"]
                ].copy()

                recent["date"] = recent["date"].dt.strftime("%d %b %Y")

                st.dataframe(
                    recent,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "date": "Date",
                        "transaction_type": "Type",
                        "category": "Category",
                        "amount_inr": st.column_config.NumberColumn(
                            "Amount",
                            format="₹%,.2f"
                        )
                    }
                )

                st.caption("Showing your 7 most recent transactions.")
   
    elif page == "Add Income / Expense":
        hero(
            "Add a Transaction",
            "Record your income and expenses to keep your financial records updated.",
            "PERSONAL FINANCE"
        )

        st.subheader("Transaction Details")

        # Select transaction type
        typ = st.selectbox(
            "What would you like to record?",
            ["expense", "income"],
            format_func=lambda x: "Expense" if x == "expense" else "Income"
        )

        # Different categories for income and expenses
        expense_categories = [
            "Food", "Rent", "Travel", "Utilities",
            "Entertainment", "Education", "Health",
            "Shopping", "Savings", "Other"
        ]

        income_categories = [
            "Salary", "Freelance", "Bonus",
            "Investment", "Other"
        ]

        categories = (
            expense_categories if typ == "expense"
            else income_categories
        )

        with st.form("personal_transaction_form", clear_on_submit=True):

            col1, col2 = st.columns(2)

            with col1:
                amount = st.number_input(
                    "Amount (₹)",
                    min_value=0.01,
                    value=500.0,
                    step=50.0,
                    format="%.2f"
                )

                txdate = st.date_input(
                    "Transaction Date",
                    value=date.today(),
                    max_value=date.today()
                )

            with col2:
                category = st.selectbox(
                    "Category",
                    categories
                )

                mode = st.selectbox(
                    "Payment Mode",
                    ["UPI", "Cash", "Card", "Bank Transfer", "Other"]
                )

            location = st.text_input(
                "Location (Optional)",
                placeholder="e.g. Pune"
            )

            notes = st.text_area(
                "Description (Optional)",
                placeholder="e.g. Monthly groceries, December salary",
                max_chars=250,
                height=90
            )

            st.divider()

            save = st.form_submit_button(
                "Save Transaction",
                width="stretch",
                type="primary"
            )

        if save:
            if amount <= 0:
                st.error("Please enter an amount greater than zero.")

            else:
                transaction_id = str(uuid.uuid4())

                add_user_transaction(
                    current_user,
                    (
                        transaction_id,
                        str(txdate),
                        typ,
                        category,
                        float(amount),
                        mode,
                        location.strip(),
                        notes.strip()
                    )
                )

                st.success(
                    f"{typ.title()} of {money(amount)} saved successfully!"
                )

                st.balloons()
                st.rerun()

        st.divider()

        st.caption(
            "Your transactions are stored in your private account database. "
            "They are not added to the original Kaggle dataset."
        )


    elif page == "Transaction History":
        hero(
            "Transaction History",
            "Search, filter, analyse, export and manage your personal transactions."
        )

        if u.empty:
            empty_state(
                "No transactions found. Add your first income or expense."
            )

        else:
            filtered = u.copy()

            filtered["date"] = pd.to_datetime(
                filtered["date"], errors="coerce"
            )

            filtered["amount_inr"] = pd.to_numeric(
                filtered["amount_inr"], errors="coerce"
            )

            st.subheader("Find Your Transactions")

            # Search
            search_query = st.text_input(
                "Search transactions",
                placeholder="Search category, notes or location..."
            )

            # Filters
            c1, c2, c3 = st.columns(3)

            with c1:
                transaction_type = st.selectbox(
                    "Transaction Type",
                    ["All", "income", "expense"]
                )

            with c2:
                categories = sorted(
                    u["category"].dropna().unique().tolist()
                )

                selected_category = st.selectbox(
                    "Category",
                    ["All"] + categories
                )

            with c3:
                payment_modes = sorted(
                    u["payment_mode"].dropna().unique().tolist()
                )

                selected_mode = st.selectbox(
                    "Payment Mode",
                    ["All"] + payment_modes
                )

            # Date range
            valid_dates = filtered["date"].dropna()

            if not valid_dates.empty:
                min_date = valid_dates.min().date()
                max_date = valid_dates.max().date()

                date_range = st.date_input(
                    "Date Range",
                    value=(min_date, max_date),
                    min_value=min_date,
                    max_value=max_date
                )

                if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
                    start_date, end_date = date_range

                    filtered = filtered[
                        filtered["date"].dt.date.between(
                            start_date,
                            end_date
                        )
                    ]

            # Apply filters
            if transaction_type != "All":
                filtered = filtered[
                    filtered["transaction_type"] == transaction_type
                ]

            if selected_category != "All":
                filtered = filtered[
                    filtered["category"] == selected_category
                ]

            if selected_mode != "All":
                filtered = filtered[
                    filtered["payment_mode"] == selected_mode
                ]

            if search_query.strip():
                query = search_query.strip()

                search_columns = [
                    "category",
                    "notes",
                    "location"
                ]

                mask = pd.Series(
                    False,
                    index=filtered.index
                )

                for column in search_columns:
                    mask |= filtered[column].astype(str).str.contains(
                        query,
                        case=False,
                        na=False,
                        regex=False
                    )

                filtered = filtered[mask]

            filtered = filtered.sort_values(
                "date",
                ascending=False
            )

            # Summary
            st.divider()
            st.subheader("Transaction Summary")

            income_total = float(
                filtered.loc[
                    filtered["transaction_type"] == "income",
                    "amount_inr"
                ].sum()
            )

            expense_total = float(
                filtered.loc[
                    filtered["transaction_type"] == "expense",
                    "amount_inr"
                ].sum()
            )

            net_total = income_total - expense_total

            a, b, c, d = st.columns(4)

            a.metric(
                "Transactions",
                len(filtered)
            )

            b.metric(
                "Income",
                money(income_total)
            )

            c.metric(
                "Expenses",
                money(expense_total)
            )

            d.metric(
                "Net Balance",
                money(net_total)
            )

            st.divider()

            # Transaction table
            st.subheader("Your Transactions")

            if filtered.empty:
                st.info(
                    "No transactions match your selected filters."
                )

            else:
                display_df = filtered[
                    [
                        "date",
                        "transaction_type",
                        "category",
                        "amount_inr",
                        "payment_mode",
                        "location",
                        "notes"
                    ]
                ].copy()

                display_df["date"] = (
                    display_df["date"].dt.strftime("%d %b %Y")
                )

                display_df = display_df.rename(columns={
                    "date": "Date",
                    "transaction_type": "Type",
                    "category": "Category",
                    "amount_inr": "Amount (₹)",
                    "payment_mode": "Payment Mode",
                    "location": "Location",
                    "notes": "Description"
                })

                st.dataframe(
                    display_df,
                    width="stretch",
                    hide_index=True
                )

                # CSV export
                st.download_button(
                    "Download Filtered Transactions (CSV)",
                    filtered.to_csv(index=False).encode("utf-8"),
                    "finora_transaction_history.csv",
                    "text/csv",
                    width="stretch"
                )

            # Delete transaction
            st.divider()
            st.subheader("Manage Transactions")

            transaction_options = {
                (
                    f"{row.date:%d %b %Y} | "
                    f"{row.category} | "
                    f"{money(row.amount_inr)} | "
                    f"{row.transaction_type}"
                ): row.transaction_id
                for row in filtered.itertuples()
                if pd.notna(row.date)
            }

            if transaction_options:
                selected_transaction = st.selectbox(
                    "Select transaction to delete",
                    list(transaction_options.keys())
                )

                confirm_delete = st.checkbox(
                    "I confirm that I want to permanently delete this transaction."
                )

                if st.button(
                    "Delete Transaction",
                    type="primary",
                    disabled=not confirm_delete,
                    width="stretch"
                ):
                    delete_user_transaction(
                        current_user,
                        transaction_options[selected_transaction]
                    )

                    st.success("Transaction deleted successfully!")
                    st.rerun()

            else:
                st.info(
                    "No transactions available for deletion under these filters."
                )

            st.caption(
                "All changes affect only your personal transaction database. "
                "Deleted transactions cannot be recovered from this page."
            )

    elif page == "Spending Analytics":
        hero(
            "Personal Spending Analytics",
            "Understand where your money goes, how you spend and how your expenses change over time.",
            "PERSONAL FINANCIAL INTELLIGENCE"
        )

        if ue.empty:
            empty_state(
                "Add expense transactions to unlock your spending analytics."
            )

        else:
            analytics = ue.copy()

            analytics["category"] = (
                analytics["category"]
                .fillna("Unknown")
                .replace("", "Unknown")
            )

            analytics["payment_mode"] = (
                analytics["payment_mode"]
                .fillna("Unknown")
                .replace("", "Unknown")
            )

            analytics["amount_inr"] = pd.to_numeric(
                analytics["amount_inr"],
                errors="coerce"
            )

            analytics = analytics.dropna(subset=["amount_inr"])
            analytics = analytics[analytics["amount_inr"] > 0]

            if analytics.empty:
                empty_state("No valid expense amounts available.")

            else:
                total_spending = analytics["amount_inr"].sum()
                avg_transaction = analytics["amount_inr"].mean()
                transaction_count = len(analytics)

                # Spending overview
                st.subheader("Your Spending Overview")

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Total Spending",
                    money(total_spending)
                )

                c2.metric(
                    "Average Transaction",
                    money(avg_transaction)
                )

                c3.metric(
                    "Expense Transactions",
                    f"{transaction_count:,}"
                )

                st.divider()

                # Category-wise spending
                st.subheader("Category-wise Spending")

                category_data = (
                    analytics.groupby("category", as_index=False)
                    ["amount_inr"]
                    .sum()
                    .sort_values("amount_inr", ascending=False)
                )

                left, right = st.columns(2)

                with left:
                    fig = px.bar(
                        category_data,
                        x="amount_inr",
                        y="category",
                        orientation="h",
                        text_auto=",.0f",
                        color="amount_inr",
                        color_continuous_scale=[
                            "#21C7D9",
                            "#7657F6"
                        ],
                        labels={
                            "amount_inr": "Spending (INR)",
                            "category": "Category"
                        }
                    )

                    fig.update_layout(
                        yaxis={"categoryorder": "total ascending"},
                        showlegend=False
                    )

                    fig.update_xaxes(tickformat=",.0f")

                    st.plotly_chart(
                        chart_layout(fig, 380),
                        width="stretch"
                    )

                with right:
                    fig = px.pie(
                        category_data,
                        names="category",
                        values="amount_inr",
                        hole=0.55,
                        color_discrete_sequence=(
                            px.colors.qualitative.Bold
                        )
                    )

                    fig.update_traces(
                        textposition="inside",
                        textinfo="percent"
                    )

                    st.plotly_chart(
                        chart_layout(fig, 380),
                        width="stretch"
                    )

                # Top spending category
                top_category = category_data.iloc[0]

                st.info(
                    f"Your highest spending category is "
                    f"**{top_category['category']}**, accounting for "
                    f"**{money(top_category['amount_inr'])}** "
                    f"of your recorded expenses."
                )

                st.divider()

                # Payment mode analysis
                st.subheader("Payment Mode Analysis")

                payment_data = (
                    analytics.groupby("payment_mode", as_index=False)
                    ["amount_inr"]
                    .sum()
                    .sort_values("amount_inr", ascending=False)
                )

                fig = px.bar(
                    payment_data,
                    x="payment_mode",
                    y="amount_inr",
                    color="payment_mode",
                    text_auto=",.0f",
                    color_discrete_sequence=(
                        px.colors.qualitative.Bold
                    )
                )

                fig.update_layout(
                    showlegend=False,
                    xaxis_title="Payment Mode",
                    yaxis_title="Total Spending (INR)"
                )

                fig.update_yaxes(tickformat=",.0f")

                st.plotly_chart(
                    chart_layout(fig, 350),
                    width="stretch"
                )

                st.divider()

                # Monthly spending trend
                st.subheader("Monthly Spending Trend")

                dated_expenses = analytics.dropna(
                    subset=["date"]
                ).copy()

                if dated_expenses.empty:
                    st.info(
                        "Valid transaction dates are unavailable "
                        "for monthly trend analysis."
                    )

                else:
                    monthly_data = (
                        dated_expenses
                        .assign(
                            month=dated_expenses["date"]
                            .dt.to_period("M").astype(str)
                        )
                        .groupby("month", as_index=False)
                        ["amount_inr"]
                        .sum()
                        .sort_values("month")
                    )

                    fig = px.line(
                        monthly_data,
                        x="month",
                        y="amount_inr",
                        markers=True,
                        text="amount_inr",
                        color_discrete_sequence=["#7657F6"],
                        labels={
                            "month": "Month",
                            "amount_inr": "Monthly Spending (INR)"
                        }
                    )

                    fig.update_traces(
                        line_width=3,
                        hovertemplate=(
                            "%{x}<br>Spending: ₹%{y:,.2f}"
                            "<extra></extra>"
                        )
                    )

                    fig.update_yaxes(tickformat=",.0f")

                    st.plotly_chart(
                        chart_layout(fig, 400),
                        width="stretch"
                    )

                    st.caption(
                        "Monthly spending is calculated from your "
                        "recorded expense transactions."
                    )

    
    elif page == "Income vs Expense":
        hero(
            "Income vs Expense Analysis",
            "Understand your cash flow, compare income with expenses and monitor your savings.",
            "PERSONAL CASH FLOW"
        )

        if u.empty:
            empty_state("Add income and expense transactions to begin.")

        else:
            valid = u.dropna(
                subset=["date", "amount_inr", "transaction_type"]
            ).copy()

            valid["amount_inr"] = pd.to_numeric(
                valid["amount_inr"], errors="coerce"
            )
            valid = valid.dropna(subset=["amount_inr"])
            valid = valid[valid["amount_inr"] > 0]

            income = valid.loc[
                valid["transaction_type"] == "income", "amount_inr"
            ].sum()

            expenses = valid.loc[
                valid["transaction_type"] == "expense", "amount_inr"
            ].sum()

            net_balance = income - expenses

            savings_rate = (
                net_balance / income * 100 if income > 0 else None
            )

            # Financial overview
            st.subheader("Overall Cash Flow")

            c1, c2, c3 = st.columns(3)

            c1.metric("Total Income", money(income))
            c2.metric("Total Expenses", money(expenses))
            c3.metric("Net Cash Flow", money(net_balance))

            if net_balance < 0:
                st.warning(
                    "Your recorded expenses exceed your recorded income."
                )
            elif income == 0:
                st.info("Record income to calculate your savings rate.")
            else:
                st.success(
                    "Your recorded income exceeds your recorded expenses."
                )

            st.divider()

            # Income vs expense chart
            st.subheader("Income vs Expense Comparison")

            comparison = pd.DataFrame({
                "Type": ["Income", "Expenses"],
                "Amount": [income, expenses]
            })

            fig = px.bar(
                comparison,
                x="Type",
                y="Amount",
                color="Type",
                text_auto=",.2f",
                color_discrete_map={
                    "Income": "#21C7D9",
                    "Expenses": "#F36AA8"
                }
            )

            fig.update_layout(
                showlegend=False,
                yaxis_title="Amount (INR)"
            )
            fig.update_yaxes(tickformat=",.0f")

            st.plotly_chart(
                chart_layout(fig, 350),
                width="stretch"
            )

            st.divider()

            # Monthly cash flow
            st.subheader("Monthly Cash Flow")

            monthly = (
                valid.assign(
                    month=valid["date"].dt.to_period("M").astype(str)
                )
                .pivot_table(
                    index="month",
                    columns="transaction_type",
                    values="amount_inr",
                    aggfunc="sum",
                    fill_value=0
                )
                .reset_index()
                .sort_values("month")
            )

            for column in ["income", "expense"]:
                if column not in monthly.columns:
                    monthly[column] = 0

            monthly["net_cash_flow"] = (
                monthly["income"] - monthly["expense"]
            )

            fig = px.bar(
                monthly,
                x="month",
                y=["income", "expense"],
                barmode="group",
                color_discrete_map={
                    "income": "#21C7D9",
                    "expense": "#F36AA8"
                },
                labels={
                    "month": "Month",
                    "value": "Amount (INR)",
                    "variable": "Type"
                }
            )

            fig.update_yaxes(tickformat=",.0f")

            st.plotly_chart(
                chart_layout(fig, 380),
                width="stretch"
            )

            # Monthly net cash flow
            st.subheader("Monthly Net Cash Flow")

            fig = px.bar(
                monthly,
                x="month",
                y="net_cash_flow",
                color="net_cash_flow",
                color_continuous_scale=[
                    "#F36AA8", "#7657F6", "#21C7D9"
                ],
                text_auto=",.2f"
            )

            fig.add_hline(y=0, line_dash="dash")

            fig.update_yaxes(tickformat=",.0f")

            st.plotly_chart(
                chart_layout(fig, 330),
                width="stretch"
            )

            st.divider()

            # Savings analysis
            st.subheader("Savings Analysis")

            a, b = st.columns(2)

            with a:
                st.metric(
                    "Savings Rate",
                    f"{savings_rate:.2f}%"
                    if savings_rate is not None else "—"
                )

                if savings_rate is not None:
                    st.progress(
                        min(max(savings_rate, 0), 100) / 100
                    )

            with b:
                expense_ratio = (
                    expenses / income * 100 if income > 0 else None
                )

                st.metric(
                    "Expense-to-Income Ratio",
                    f"{expense_ratio:.2f}%"
                    if expense_ratio is not None else "—"
                )

            st.caption(
                "Savings rate = (Income − Expenses) / Income × 100. "
                "These figures are based on all recorded transactions, "
                "not investment returns or verified bank balances."
            )

            st.divider()

            st.subheader("Monthly Cash Flow Summary")

            monthly_display = monthly.copy()

            monthly_display.columns = [
                "Month",
                "Income",
                "Expenses",
                "Net Cash Flow"
            ]

            st.dataframe(
                monthly_display,
                width="stretch",
                hide_index=True,
                column_config={
                    "Income": st.column_config.NumberColumn(
                        format="₹%,.2f"
                    ),
                    "Expenses": st.column_config.NumberColumn(
                        format="₹%,.2f"
                    ),
                    "Net Cash Flow": st.column_config.NumberColumn(
                        format="₹%,.2f"
                    )
                }
            )
    
    
    elif page == "Budget Planner":
        hero(
            "Personal Budget Planner",
            "Plan monthly spending, track category limits and monitor your budget."
        )

        if ue.empty:
            empty_state(
                "Add at least one expense transaction to start planning your budget."
            )

        else:
            # Load saved budgets
            monthly_budgets, category_budgets = load_budgets(username)

            # Prepare expense data
            expenses = ue.copy()
            expenses["date"] = pd.to_datetime(
                expenses["date"], errors="coerce"
            )
            expenses["amount_inr"] = pd.to_numeric(
                expenses["amount_inr"], errors="coerce"
            )
            expenses = expenses.dropna(
                subset=["date", "amount_inr", "category"]
            )

            categories = sorted(
                expenses["category"].dropna().unique().tolist()
            )

            if not categories:
                empty_state("No valid expense categories found.")

            else:
                # Available months
                month_options = sorted(
                    set(
                        expenses["date"].dt.to_period("M")
                        .astype(str).tolist()
                        + list(monthly_budgets.keys())
                        + [m for m, c in category_budgets.keys()]
                        + [pd.Timestamp.today().strftime("%Y-%m")]
                    )
                )

                st.subheader("Set Your Monthly Budget")

                selected_month = st.selectbox(
                    "Select Month",
                    month_options,
                    index=len(month_options) - 1,
                    key="budget_month"
                )

                budget_category = st.selectbox(
                    "Select Category",
                    categories,
                    key="budget_category"
                )

                # Overall monthly budget
                st.markdown("#### Overall Monthly Budget")

                with st.form("overall_budget_form"):
                    overall_limit = st.number_input(
                        "Monthly Budget (₹)",
                        min_value=1.0,
                        value=float(
                            monthly_budgets.get(selected_month, 10000.0)
                        ),
                        step=500.0
                    )

                    save_overall = st.form_submit_button(
                        "Save Overall Budget",
                        width="stretch"
                    )

                if save_overall:
                    save_monthly_budget(
                        username,
                        selected_month,
                        overall_limit
                    )
                    st.success("Overall budget saved successfully!")
                    st.rerun()

                # Category budget
                st.markdown("#### Category Budget")

                with st.form("category_budget_form"):
                    category_limit = st.number_input(
                        f"Budget for {budget_category} (₹)",
                        min_value=1.0,
                        value=float(
                            category_budgets.get(
                                (selected_month, budget_category),
                                5000.0
                            )
                        ),
                        step=500.0
                    )

                    save_category = st.form_submit_button(
                        "Save Category Budget",
                        width="stretch"
                    )

                if save_category:
                    save_category_budget(
                        username,
                        selected_month,
                        budget_category,
                        category_limit
                    )
                    st.success("Category budget saved successfully!")
                    st.rerun()

                # Reload saved budgets
                monthly_budgets, category_budgets = load_budgets(username)

                # Selected month expenses
                month_expenses = expenses[
                    expenses["date"].dt.to_period("M").astype(str)
                    == selected_month
                ]

                total_spent = float(
                    month_expenses["amount_inr"].sum()
                )

                st.divider()
                st.subheader(
                    f"Budget Overview — {selected_month}"
                )

                # Overall budget analysis
                if selected_month in monthly_budgets:
                    limit = float(monthly_budgets[selected_month])
                    remaining = limit - total_spent
                    used = total_spent / limit * 100

                    a, b, c = st.columns(3)

                    a.metric(
                        "Total Spent",
                        money(total_spent)
                    )

                    b.metric(
                        "Monthly Budget",
                        money(limit)
                    )

                    c.metric(
                        "Remaining Budget",
                        money(remaining)
                    )

                    st.write(
                        f"Overall Budget Utilisation: {used:.1f}%"
                    )

                    st.progress(
                        min(max(used / 100, 0), 1.0)
                    )

                    if used > 100:
                        st.error(
                            f"You exceeded your monthly budget by "
                            f"{money(total_spent - limit)}."
                        )

                    elif used >= 80:
                        st.warning(
                            "You have used at least 80% of your monthly budget."
                        )

                    else:
                        st.success(
                            "Your overall spending is within budget."
                        )

                else:
                    st.info(
                        "Set an overall monthly budget to see its analysis."
                    )

                # Category-wise budget analysis
                st.divider()
                st.subheader("Category-wise Budget Analysis")

                category_rows = []

                for (saved_month, category), cat_limit in category_budgets.items():

                    if saved_month == selected_month:
                        actual = float(
                            month_expenses.loc[
                                month_expenses["category"] == category,
                                "amount_inr"
                            ].sum()
                        )

                        cat_limit = float(cat_limit)

                        category_rows.append({
                            "Category": category,
                            "Budget": cat_limit,
                            "Spent": actual,
                            "Remaining": cat_limit - actual,
                            "Used (%)": round(
                                actual / cat_limit * 100, 1
                            )
                        })

                if category_rows:
                    budget_df = pd.DataFrame(category_rows)

                    st.dataframe(
                        budget_df,
                        width="stretch",
                        hide_index=True
                    )

                    st.markdown("#### Category Budget Utilisation")

                    for _, row in budget_df.iterrows():
                        st.write(
                            f"**{row['Category']}** — "
                            f"{row['Used (%)']:.1f}% used"
                        )

                        st.progress(
                            min(max(row["Used (%)"] / 100, 0), 1.0)
                        )

                        if row["Used (%)"] > 100:
                            st.error(
                                f"{row['Category']} is over budget by "
                                f"{money(-row['Remaining'])}."
                            )

                        elif row["Used (%)"] >= 80:
                            st.warning(
                                f"{row['Category']} is approaching its budget limit."
                            )

                    # Budget vs actual chart
                    st.markdown("#### Budget vs Actual Spending")

                    fig = px.bar(
                        budget_df,
                        x="Category",
                        y=["Budget", "Spent"],
                        barmode="group",
                        title="Category-wise Budget Comparison",
                        color_discrete_sequence=[
                            "#7657F6",
                            "#F36AA8"
                        ]
                    )

                    st.plotly_chart(
                        chart_layout(fig),
                        width="stretch"
                    )

                    # Export category budget report
                    st.download_button(
                        "Download Budget Report",
                        budget_df.to_csv(index=False).encode("utf-8"),
                        f"finora_budget_{selected_month}.csv",
                        "text/csv",
                        width="stretch"
                    )

                else:
                    st.info(
                        "No category budgets have been set for this month."
                    )

                # Budget vs actual overall analysis
                st.divider()
                st.subheader("Budget vs Actual Analysis")

                if selected_month in monthly_budgets:
                    overall_comparison = pd.DataFrame({
                        "Type": ["Monthly Budget", "Actual Spending"],
                        "Amount": [
                            float(monthly_budgets[selected_month]),
                            total_spent
                        ]
                    })

                    fig = px.bar(
                        overall_comparison,
                        x="Type",
                        y="Amount",
                        color="Type",
                        title="Overall Monthly Budget Comparison",
                        color_discrete_map={
                            "Monthly Budget": "#7657F6",
                            "Actual Spending": "#F36AA8"
                        }
                    )

                    st.plotly_chart(
                        chart_layout(fig),
                        width="stretch"
                    )

                else:
                    st.info(
                        "Set an overall monthly budget to unlock "
                        "the monthly comparison chart."
                    )

                st.caption(
                    "Your budgets are stored in your personal database. "
                    "Budget utilisation is based on recorded expenses "
                    "for the selected calendar month."
                )

    elif page == "Savings Tracker":
        hero(
            "Savings Tracker",
            "Track your monthly income, expenses and savings performance."
        )

        if u.empty:
            empty_state("Add income and expense transactions to start tracking savings.")
        else:
            valid = u.dropna(
                subset=["date", "amount_inr", "transaction_type"]
            ).copy()

            if valid.empty:
                empty_state("No valid dated transactions are available.")
            else:
                monthly = (
                    valid.assign(
                        month=valid["date"].dt.to_period("M").astype(str)
                    )
                    .pivot_table(
                        index="month",
                        columns="transaction_type",
                        values="amount_inr",
                        aggfunc="sum",
                        fill_value=0
                    )
                    .reset_index()
                )

                for col in ["income", "expense"]:
                    if col not in monthly.columns:
                        monthly[col] = 0.0

                monthly["Net Savings"] = (
                    monthly["income"] - monthly["expense"]
                )

                monthly["Savings Rate (%)"] = np.where(
                    monthly["income"] > 0,
                    monthly["Net Savings"] / monthly["income"] * 100,
                    np.nan
                )

                latest = monthly.iloc[-1]

                st.subheader("Latest month")

                a, b, c = st.columns(3)
                a.metric("Income", money(latest["income"]))
                b.metric("Expenses", money(latest["expense"]))
                c.metric("Net savings", money(latest["Net Savings"]))

                if pd.notna(latest["Savings Rate (%)"]):
                    rate = latest["Savings Rate (%)"]
                    st.metric("Monthly savings rate", f"{rate:.1f}%")
                    st.progress(min(max(rate / 100, 0), 1))
                else:
                    st.info("Add income for this month to calculate the savings rate.")

                st.divider()
                st.subheader("Monthly savings trend")

                fig = px.bar(
                    monthly,
                    x="month",
                    y="Net Savings",
                    color="Net Savings",
                    color_continuous_scale="Teal",
                    labels={
                        "month": "Month",
                        "Net Savings": "Net savings (₹)"
                    }
                )
                st.plotly_chart(
                    chart_layout(fig),
                    width="stretch"
                )

                st.subheader("Income vs expenses")

                flow = monthly.melt(
                    id_vars="month",
                    value_vars=["income", "expense"],
                    var_name="Type",
                    value_name="Amount"
                )

                fig = px.bar(
                    flow,
                    x="month",
                    y="Amount",
                    color="Type",
                    barmode="group",
                    color_discrete_map={
                        "income": "#21C7D9",
                        "expense": "#F36AA8"
                    }
                )
                st.plotly_chart(
                    chart_layout(fig),
                    width="stretch"
                )

                st.subheader("Monthly savings summary")

                st.dataframe(
                    monthly.rename(columns={
                        "month": "Month",
                        "income": "Income",
                        "expense": "Expenses"
                    }).round(2),
                    width="stretch",
                    hide_index=True
                )

                st.caption(
                    "Net savings = recorded income − recorded expenses. "
                    "This tracker uses your personal transaction records."
                )
    
   
    elif page == "Spending Alerts":
        hero(
            "Spending Alerts",
            "Identify unusually high expenses in your personal transaction history."
        )

        if len(ue) < 4:
            empty_state(
                "Add at least four expense transactions to detect unusual spending."
            )
        else:
            alerts = ue.dropna(
                subset=["amount_inr", "category"]
            ).copy()

            if len(alerts) < 4:
                empty_state("Not enough valid expense records for analysis.")
            else:
                alerts["amount_inr"] = pd.to_numeric(
                    alerts["amount_inr"],
                    errors="coerce"
                )
                alerts = alerts.dropna(subset=["amount_inr"])

                alert_rows = []

                for category, group in alerts.groupby("category"):
                    if len(group) < 4:
                        continue

                    q1 = group["amount_inr"].quantile(0.25)
                    q3 = group["amount_inr"].quantile(0.75)
                    iqr = q3 - q1
                    threshold = q3 + 1.5 * iqr

                    unusual = group[group["amount_inr"] > threshold]

                    for _, transaction in unusual.iterrows():
                        alert_rows.append({
                            "Date": transaction["date"],
                            "Category": category,
                            "Amount (₹)": transaction["amount_inr"],
                            "Threshold (₹)": threshold,
                            "Notes": transaction.get("notes", "")
                        })

                alert_df = pd.DataFrame(alert_rows)

                st.subheader("Alert overview")

                a, b = st.columns(2)
                a.metric("Expenses analysed", len(alerts))
                b.metric("Unusual expenses", len(alert_df))

                if alert_df.empty:
                    st.success(
                        "No unusual expenses were detected using the current threshold."
                    )
                else:
                    alert_df = alert_df.sort_values(
                        "Amount (₹)",
                        ascending=False
                    )

                    st.warning(
                        f"{len(alert_df)} transactions crossed their "
                        "category-wise outlier thresholds."
                    )

                    st.subheader("Unusual expense records")

                    st.dataframe(
                        alert_df,
                        width="stretch",
                        hide_index=True
                    )

                    st.subheader("Unusual spending by category")

                    category_counts = (
                        alert_df.groupby("Category")
                        .size()
                        .reset_index(name="Alerts")
                        .sort_values("Alerts", ascending=False)
                    )

                    fig = px.bar(
                        category_counts,
                        x="Category",
                        y="Alerts",
                        color_discrete_sequence=["#F36AA8"]
                    )

                    st.plotly_chart(
                        chart_layout(fig),
                        width="stretch"
                    )

                    st.download_button(
                        "Download spending alerts (CSV)",
                        alert_df.to_csv(index=False).encode("utf-8"),
                        "finora_spending_alerts.csv",
                        "text/csv",
                        width="stretch"
                    )

                st.caption(
                    "Method: Category-wise IQR outlier detection "
                    "(Q3 + 1.5 × IQR). Categories with fewer than four "
                    "records are excluded. An alert indicates an unusual "
                    "amount, not fraud."
                )

     # ----------------------- UPDATED PERSONAL FORECAST -----------------------
    
    elif page == "Personal Forecast":
        hero(
            "Personal Forecast",
            "Understand your spending pattern and estimate your next month's expenses using your personal financial history."
        )

        from sklearn.linear_model import LinearRegression
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.metrics import (
            mean_absolute_error,
            mean_squared_error,
            r2_score
        )

        personal_expenses = u[
            u["transaction_type"] == "expense"
        ].copy()

        personal_expenses["date"] = pd.to_datetime(
            personal_expenses["date"], errors="coerce"
        )

        personal_expenses["amount_inr"] = pd.to_numeric(
            personal_expenses["amount_inr"], errors="coerce"
        )

        personal_expenses = personal_expenses.dropna(
            subset=["date", "amount_inr"]
        )

        # Leave out the unfinished current month
        this_month = pd.Timestamp.today().to_period("M").to_timestamp()
        personal_expenses = personal_expenses[
            personal_expenses["date"] < this_month
        ]

        if personal_expenses.empty:
            empty_state(
                "Add expenses from a completed month to generate your personal forecast."
            )

        else:
            
            # Monthly expenses for dashboard display
            monthly_expenses = (
                personal_expenses
                .set_index("date")["amount_inr"]
                .resample("MS")
                .sum()
            )

            all_months = pd.date_range(
                start=monthly_expenses.index.min(),
                end=monthly_expenses.index.max(),
                freq="MS"
            )

            # Forecasting data: preserve missing months as NaN
            monthly_forecast_expenses = (
                personal_expenses
                .set_index("date")["amount_inr"]
                .resample("MS")
                .sum(min_count=1)
                .reindex(all_months)
            )

            # Dashboard display only: show missing months as zero
            monthly_expenses = (
                monthly_forecast_expenses
                .fillna(0)
                .astype(float)
            )

            # Monthly expense recording coverage

            months_with_records = (
                personal_expenses["date"]
                .dt.to_period("M")
                .nunique()
            )

            months_without_records = (
                len(monthly_expenses) - months_with_records
            )

            if months_without_records > 0:
               st.info(
                   f"{months_without_records} month(s) have no recorded "
                   "expense transactions. These months are excluded "
                   "from spending analytics and ML forecasting rather "
                   "than being treated as zero expenses."
                ) 

            history = pd.DataFrame({
                "Month": monthly_expenses.index,
                "Expenses": monthly_expenses.values
            })

            st.subheader("Your spending history")

            col1, col2 = st.columns(2)

            col1.metric(
                "Total recorded expenses",
                money(monthly_expenses.sum())
            )

            col2.metric(
                "Months of transaction history",
                len(monthly_expenses)
            )
            chart_data = monthly_forecast_expenses.rename("Expenses").reset_index()
            chart_data.columns = ["Month", "Expenses"]
            fig = px.line(
                chart_data,
                x="Month",
                y="Expenses",
                markers=True,
                title="Monthly personal expenses"
            )
            fig.update_traces(connectgaps=False)
                        # PERSONAL CATEGORY ANALYSIS
            st.divider()
            st.subheader("Category-wise Spending Analysis")

            category_expenses = (
                personal_expenses
                .groupby("category")["amount_inr"]
                .sum()
                .sort_values(ascending=False)
                .reset_index()
            )

            if not category_expenses.empty:

                highest_category = category_expenses.iloc[0]

                col1, col2 = st.columns(2)

                col1.metric(
                    "Highest Spending Category",
                    highest_category["category"]
                )

                col2.metric(
                    "Amount Spent",
                    money(highest_category["amount_inr"])
                )

                category_chart = px.pie(
                    category_expenses,
                    names="category",
                    values="amount_inr",
                    hole=0.45,
                    title="Your Expense Distribution"
                )

                st.plotly_chart(
                    chart_layout(category_chart, 400),
                    width="stretch",
                    key="personal_category_pie"
                )

                category_expenses["amount_inr"] = (
                    category_expenses["amount_inr"].apply(money)
                )

                st.dataframe(
                    category_expenses,
                    width="stretch",
                    hide_index=True
                )

            st.plotly_chart(
                chart_layout(fig),
                width="stretch"
            )

            # MONTHLY SPENDING CHANGE ANALYSIS
            
            st.divider()
            st.subheader("Monthly Spending Change Analysis")

            # Include only months with recorded expense transactions
            monthly_analysis = (
                monthly_forecast_expenses
                .dropna()
                .rename_axis("Month")
                .reset_index(name="Expenses")
            )

            monthly_analysis["Previous Recorded Month"] = (
                monthly_analysis["Expenses"].shift(1)
            )

            monthly_analysis["Change"] = (
                monthly_analysis["Expenses"]
                - monthly_analysis["Previous Recorded Month"]
            )

            monthly_analysis["Change Percentage"] = np.where(
                monthly_analysis["Previous Recorded Month"] > 0,
                (
                    monthly_analysis["Change"]
                    / monthly_analysis["Previous Recorded Month"]
                ) * 100,
                np.nan
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Average Monthly Expenses",
                money(monthly_analysis["Expenses"].mean())
            )

            col2.metric(
                "Highest Spending Month",
                monthly_analysis.loc[
                    monthly_analysis["Expenses"].idxmax(),
                    "Month"
                ].strftime("%B %Y")
            )

            col3.metric(
                "Lowest Spending Month",
                monthly_analysis.loc[
                    monthly_analysis["Expenses"].idxmin(),
                    "Month"
                ].strftime("%B %Y")
            )

            st.write("**Change vs Previous Recorded Month**")

            display_analysis = monthly_analysis.copy()

            display_analysis["Month"] = (
                display_analysis["Month"].dt.strftime("%B %Y")
            )

            display_analysis["Expenses"] = (
                display_analysis["Expenses"].apply(money)
            )

            display_analysis["Previous Recorded Month"] = (
                display_analysis["Previous Recorded Month"].apply(
                    lambda x: money(x) if pd.notna(x) else "N/A"
                )
            )

            display_analysis["Change"] = (
                display_analysis["Change"].apply(
                    lambda x: money(x) if pd.notna(x) else "N/A"
                )
            )

            display_analysis["Change Percentage"] = (
                display_analysis["Change Percentage"].apply(
                    lambda x: f"{x:+.2f}%" if pd.notna(x) else "N/A"
                )
            )

            st.dataframe(
                display_analysis,
                width="stretch",
                hide_index=True
            )
            # EXPENSE CATEGORY TRENDS
            st.divider()
            st.subheader("Expense Category Trends")

            category_trends = (
                personal_expenses
                .assign(
                    Month=personal_expenses["date"].dt.to_period("M").astype(str)
                )
                .groupby(["Month", "category"])["amount_inr"]
                .sum()
                .reset_index()
            )

            if not category_trends.empty:

                trend_fig = px.line(
                    category_trends,
                    x="Month",
                    y="amount_inr",
                    color="category",
                    markers=True,
                    title="Monthly Spending by Category"
                )

                trend_fig.update_layout(
                    xaxis_title="Month",
                    yaxis_title="Expense Amount (₹)",
                    legend_title="Category"
                )

                trend_fig.update_yaxes(tickformat=",.0f")

                st.plotly_chart(
                    chart_layout(trend_fig, 420),
                    width="stretch",
                    key="personal_expense_category_trends"
                )

                st.caption(
                    "Track how much you spend in each category "
                    "across the months recorded in your account."
                )


            # PERSONAL SPENDING CONSISTENCY SCORE
            st.divider()
            st.subheader("Personal Spending Consistency")
            # Calculate consistency using recorded months only
            monthly_values = (
                monthly_forecast_expenses
                .dropna()
                .to_numpy(dtype=float)
            )

            average_expense = float(np.mean(monthly_values))

            if average_expense > 0:
                variation = float(
                    np.std(monthly_values) / average_expense
                )

                consistency_score = max(
                    0,
                    min(100, round(100 / (1 + variation), 1))
                )

            else:
                consistency_score = 100.0

            col1, col2 = st.columns(2)

            col1.metric(
                "Spending Consistency Score",
                f"{consistency_score}/100"
            )

            col2.metric(
                "Average Monthly Expenses",
                money(average_expense)
            )

            if consistency_score >= 75:
                st.success(
                    "Your recorded monthly expenses are relatively consistent."
                )
            elif consistency_score >= 50:
                st.info(
                    "Your monthly expenses show moderate variation."
                )
            else:
                st.warning(
                    "Your monthly expenses vary considerably. "
                    "Review your spending patterns."
                )

            st.caption(
                "This experimental indicator is based on the coefficient "
                "of variation of recorded monthly expenses. It does not "
                "measure savings, debt, income or overall financial health."
            )

            # Create lag-based training records
            
            # Create lag-based records using only recorded months

            evaluation_records = []

            values = monthly_forecast_expenses.to_numpy(dtype=float)

            for i in range(3, len(values)):

                monthly_window = values[i - 3:i + 1]

                # Skip records containing missing months
                if not np.isfinite(monthly_window).all():
                    continue

                evaluation_records.append({
                    "target_date": all_months[i],
                    "lag_1": values[i - 1],
                    "lag_2": values[i - 2],
                    "lag_3": values[i - 3],
                    "rolling_mean": np.mean(values[i - 3:i]),
                    "actual": values[i]
                })

            evaluation_df = pd.DataFrame(evaluation_records)

            feature_columns = [
                "lag_1",
                "lag_2",
                "lag_3",
                "rolling_mean"
            ]

            # Check whether the latest three consecutive months are recorded
            latest_3_complete = (
                monthly_forecast_expenses.tail(3).notna().all()
            )


            st.divider()
            st.subheader("Personal ML Forecast")

            next_month = (
                monthly_expenses.index[-1]
                + pd.DateOffset(months=1)
            )

            previous_month = float(monthly_expenses.iloc[-1])
            if len(evaluation_df) < 9 or not latest_3_complete:
                recorded_month_count = int(
                monthly_forecast_expenses.notna().sum()
                )

                calendar_month_count = len(monthly_forecast_expenses)

                st.info(
                f"Your personal expense history spans "
                f"{calendar_month_count} calendar months, "
                f"with recorded expenses in only "
                f"{recorded_month_count} months. "
                "This is not sufficient to train and evaluate "
                "Linear Regression and Random Forest reliably."
                )
                st.subheader("Current Forecast")

                if latest_3_complete:

                    forecast = float(
                        monthly_forecast_expenses.tail(3).mean()
                    )

                    st.metric(
                        f"Estimated Expenses — {next_month:%B %Y}",
                        money(forecast)
                    )

                    st.caption(
                        "Method: Three-month moving average using "
                        "three consecutive recorded months. "
                        "This is a baseline estimate, not an ML prediction."
                    )

                else:
                    st.warning(
                        "Forecast unavailable: Your latest three "
                        "consecutive months do not all have recorded "
                        "expense transactions. Record your expenses "
                        "before generating a forecast."
                    )

                st.subheader("ML Model Availability")

                st.write("**Linear Regression:** Awaiting more history")
                st.write("**Random Forest:** Awaiting more history")
                st.write("**MAE / MSE / RMSE / R²:** Not calculated")

                st.progress(
                    min(len(evaluation_df) / 9, 1.0)
                )

                st.caption(
                    "Build a longer history of recorded monthly expenses "
                    "before enabling ML model evaluation."
                )

            else:

                # Chronological 70:30 train-test split
                unique_dates = sorted(
                    evaluation_df["target_date"].unique()
                )

                split_index = max(
                    3,
                    int(len(unique_dates) * 0.7)
                )

                split_index = min(
                    split_index,
                    len(unique_dates) - 2
                )

                split_date = unique_dates[split_index]

                train_data = evaluation_df[
                    evaluation_df["target_date"] < split_date
                ]

                test_data = evaluation_df[
                    evaluation_df["target_date"] >= split_date
                ]

                X_train = train_data[feature_columns]
                y_train = train_data["actual"]

                X_test = test_data[feature_columns]
                y_test = test_data["actual"]

                # Linear Regression
                lr_model = LinearRegression()
                lr_model.fit(X_train, y_train)

                lr_predictions = np.maximum(
                    0, lr_model.predict(X_test)
                )

                # Random Forest Regressor
                rf_model = RandomForestRegressor(
                    n_estimators=100,
                    max_depth=3,
                    min_samples_leaf=1,
                    random_state=42
                )

                rf_model.fit(X_train, y_train)

                rf_predictions = np.maximum(
                    0, rf_model.predict(X_test)
                )

                # Naive baseline
                naive_predictions = X_test[
                    "lag_1"
                ].to_numpy(dtype=float)

                def calculate_metrics(actual, predicted):
                    mse = mean_squared_error(
                        actual, predicted
                    )

                    return {
                        "MAE": mean_absolute_error(
                            actual, predicted
                        ),
                        "MSE": mse,
                        "RMSE": np.sqrt(mse),
                        "R2 Score": (
                            r2_score(actual, predicted)
                            if len(actual) >= 2
                            and actual.nunique() > 1
                            else np.nan
                        )
                    }

                results = {
                    "Linear Regression": calculate_metrics(
                        y_test, lr_predictions
                    ),
                    "Random Forest": calculate_metrics(
                        y_test, rf_predictions
                    ),
                    "Naive Baseline": calculate_metrics(
                        y_test, naive_predictions
                    )
                }

                performance_df = pd.DataFrame(
                    results
                ).T.reset_index()

                performance_df.rename(
                    columns={"index": "Model"},
                    inplace=True
                )

                st.subheader("Model Performance Evaluation")

                st.caption(
                    "Models are evaluated using only your personal "
                    "monthly expense records."
                )

                st.write(
                    f"Training records: **{len(train_data)}**"
                )

                st.write(
                    f"Testing records: **{len(test_data)}**"
                )

                st.write(
                    f"Test period starts: "
                    f"**{pd.Timestamp(split_date):%B %Y}**"
                )

                st.dataframe(
                    performance_df,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Model": "Model",
                        "MAE": st.column_config.NumberColumn(
                            "MAE",
                            format="₹%,.2f"
                        ),
                        "MSE": st.column_config.NumberColumn(
                            "MSE",
                            format="%,.2f"
                        ),
                        "RMSE": st.column_config.NumberColumn(
                            "RMSE",
                            format="₹%,.2f"
                        ),
                        "R2 Score": st.column_config.NumberColumn(
                            "R² Score",
                            format="%.4f"
                        )
                    }
                )

                # Select best model based on MAE
                best_model_name = performance_df.loc[
                    performance_df["MAE"].idxmin(),
                    "Model"
                ]

                st.success(
                    f"Best model based on MAE: {best_model_name}"
                )
                                # Model reliability assessment

                valid_r2 = performance_df["R2 Score"].dropna()

                if not valid_r2.empty and (valid_r2 < 0).all():
                    st.warning(
                        "Low Forecast Reliability: All evaluated models "
                        "have negative R² scores. Although one model has "
                        "the lowest MAE, its predictions should be treated "
                        "as experimental estimates rather than reliable "
                        "forecasts. More historical data may improve evaluation."
                    )
                st.caption(
                   "Forecast limitation: This estimate is based on your recorded "
                   "monthly expense history. Unexpected expenses, incomplete records, "
                   "and changes in spending habits may affect actual expenses."
                )

                if best_model_name == "Linear Regression":
                    selected_model = LinearRegression()

                elif best_model_name == "Random Forest":
                    selected_model = RandomForestRegressor(
                        n_estimators=100,
                        max_depth=3,
                        min_samples_leaf=1,
                        random_state=42
                    )

                else:
                    selected_model = None

                # Refit selected ML model on all available records
                if selected_model is not None:
                    selected_model.fit(
                        evaluation_df[feature_columns],
                        evaluation_df["actual"]
                    )

                    latest_values = values[-3:]

                    next_features = pd.DataFrame([{
                        "lag_1": latest_values[-1],
                        "lag_2": latest_values[-2],
                        "lag_3": latest_values[-3],
                        "rolling_mean": np.mean(latest_values)
                    }])

                    forecast = max(
                        0.0,
                        float(selected_model.predict(
                            next_features
                        )[0])
                    )

                else:
                    # If Naive Baseline wins, use last month's expense
                    forecast = float(values[-1])
                
                # Model-wise next month predictions

                latest_values = values[-3:]

                next_features = pd.DataFrame([{
                    "lag_1": latest_values[-1],
                    "lag_2": latest_values[-2],
                    "lag_3": latest_values[-3],
                    "rolling_mean": np.mean(latest_values)
                }])

                # Retrain Linear Regression on all available records
                final_lr_model = LinearRegression()
                final_lr_model.fit(
                    evaluation_df[feature_columns],
                    evaluation_df["actual"]
                )

                lr_next_prediction = max(
                    0.0,
                    float(final_lr_model.predict(next_features)[0])
                )

                # Retrain Random Forest on all available records
                final_rf_model = RandomForestRegressor(
                    n_estimators=100,
                    max_depth=3,
                    min_samples_leaf=1,
                    random_state=42
                )

                final_rf_model.fit(
                    evaluation_df[feature_columns],
                    evaluation_df["actual"]
                )

                rf_next_prediction = max(
                    0.0,
                    float(final_rf_model.predict(next_features)[0])
                )

                # Naive baseline prediction
                naive_next_prediction = float(values[-1])

                # Get historical MAE for each model
                mae_values = performance_df.set_index("Model")["MAE"]

                prediction_comparison = pd.DataFrame({
                    "Model": [
                        "Linear Regression",
                        "Random Forest",
                        "Naive Baseline"
                    ],
                    "Predicted Expenses": [
                        lr_next_prediction,
                        rf_next_prediction,
                        naive_next_prediction
                    ],
                    "Historical MAE": [
                        mae_values["Linear Regression"],
                        mae_values["Random Forest"],
                        mae_values["Naive Baseline"]
                    ],
                    "Selected for Forecast": [
                        best_model_name == "Linear Regression",
                        best_model_name == "Random Forest",
                        best_model_name == "Naive Baseline"
                    ]
                })

                st.subheader("Model-wise Next Month Predictions")

                st.dataframe(
                    prediction_comparison,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Predicted Expenses": st.column_config.NumberColumn(
                            f"{next_month:%B %Y} Prediction",
                            format="₹%,.2f"
                        ),
                        "Historical MAE": st.column_config.NumberColumn(
                            "Historical MAE",
                            format="₹%,.2f"
                        ),
                        "Selected for Forecast": st.column_config.CheckboxColumn(
                            "Selected Model"
                        )
                    }
                )
                # Forecast reliability check

                baseline_difference = abs(
                    rf_next_prediction - naive_next_prediction
                )

                if naive_next_prediction > 0:
                    deviation_percentage = (
                        baseline_difference / naive_next_prediction
                    ) * 100

                    if deviation_percentage > 30:
                        st.warning(
                            f"Random Forest prediction differs from "
                            f"the Naive Baseline by "
                            f"{deviation_percentage:.1f}%. "
                            "Treat this forecast with caution because "
                            "the available personal history may not "
                            "be sufficient to capture spending patterns."
                        )

                st.divider()
                st.subheader("Next Month's Expense Prediction")

                col1, col2 = st.columns(2)

                col1.metric(
                    "Predicted Expenses",
                    money(forecast)
                )

                col2.metric(
                    "Previous Month's Expenses",
                    money(previous_month)
                )

                if previous_month > 0:
                    change = (
                        (forecast - previous_month)
                        / previous_month
                    ) * 100

                    st.metric(
                        "Expected Change",
                        f"{change:+.1f}%"
                    )

                st.success(
                    f"Estimated expenses for "
                    f"{next_month:%B %Y}: {money(forecast)}"
                )

                # Model error comparison
                st.subheader("Model Error Comparison")

                error_chart = px.bar(
                    performance_df,
                    x="Model",
                    y="MAE",
                    color="Model",
                    text_auto=".2s",
                    title="Mean Absolute Error Comparison"
                )

                error_chart.update_layout(
                    yaxis_title="Mean Absolute Error (₹)",
                    xaxis_title="",
                    showlegend=False
                )

                error_chart.update_yaxes(
                    tickformat=",.0f"
                )

                st.plotly_chart(
                    chart_layout(error_chart, 380),
                    width="stretch",
                    key="personal_model_error"
                )

                # Actual vs forecast
                forecast_chart = pd.DataFrame({
                    "Month": [
                        monthly_expenses.index[-1],
                        next_month
                    ],
                    "Amount": [
                        previous_month,
                        forecast
                    ],
                    "Type": [
                        "Actual",
                        "Forecast"
                    ]
                })

                fig = px.bar(
                    forecast_chart,
                    x="Month",
                    y="Amount",
                    color="Type",
                    barmode="group",
                    title="Previous Month vs Next Month Forecast"
                )

                st.plotly_chart(
                    chart_layout(fig),
                    width="stretch",
                    key="personal_forecast_comparison"
                )

                st.caption(
                    "The selected model is evaluated on a chronological "
                    "holdout period and then retrained on all available "
                    "personal history. Predictions are experimental "
                    "estimates, not guaranteed expenses."
                )

            st.divider()
            st.subheader("Monthly Expense Records")

            display_history = history.copy()

# Identify months with no recorded expense transactions
            display_history["Record Status"] = np.where(
              monthly_forecast_expenses.notna().values,
              "Recorded",
              "No records"
            )

            display_history["Month"] = (
              display_history["Month"].dt.strftime("%B %Y")
            )

            display_history["Expenses"] = [
              money(value) if pd.notna(value) else "No records"
              for value in monthly_forecast_expenses.values
            ]

            st.dataframe(
              display_history,
              width="stretch",
              hide_index=True
            )


    elif page == "Financial Insights":
        hero(
            "Financial Insights",
            "Discover patterns and understand where your money goes."
        )

        expenses = u[
            u["transaction_type"] == "expense"
        ].copy()

        expenses["amount_inr"] = pd.to_numeric(
            expenses["amount_inr"], errors="coerce"
        )
        expenses["date"] = pd.to_datetime(
            expenses["date"], errors="coerce"
        )

        expenses = expenses.dropna(
            subset=["amount_inr", "date"]
        )

        if expenses.empty:
            empty_state("Add expense transactions to generate financial insights.")

        else:
            total_spent = expenses["amount_inr"].sum()
            transaction_count = len(expenses)
            average_expense = expenses["amount_inr"].mean()

            category_spending = (
                expenses.groupby("category")["amount_inr"]
                .sum()
                .sort_values(ascending=False)
            )

            top_category = category_spending.index[0]
            top_category_amount = category_spending.iloc[0]

            payment_spending = (
                expenses.groupby("payment_mode")["amount_inr"]
                .sum()
                .sort_values(ascending=False)
            )

            most_used_payment = payment_spending.index[0]

            st.subheader("Your financial overview")

            c1, c2, c3 = st.columns(3)

            c1.metric("Total spent", money(total_spent))
            c2.metric("Average transaction", money(average_expense))
            c3.metric("Expense transactions", transaction_count)

            st.divider()

            st.subheader("Where does your money go?")

            left, right = st.columns(2)

            with left:
                st.markdown("**Category-wise spending**")

                category_df = (
                    category_spending
                    .reset_index()
                    .rename(columns={"amount_inr": "Amount"})
                )

                fig = px.pie(
                    category_df,
                    names="category",
                    values="Amount",
                    hole=0.45
                )

                st.plotly_chart(
                    chart_layout(fig),
                    width="stretch"
                )

            with right:
                st.markdown("**Payment mode distribution**")

                payment_df = (
                    payment_spending
                    .reset_index()
                    .rename(columns={"amount_inr": "Amount"})
                )

                fig = px.bar(
                    payment_df,
                    x="payment_mode",
                    y="Amount",
                    title="Spending by payment mode"
                )

                st.plotly_chart(
                    chart_layout(fig),
                    width="stretch"
                )

            st.divider()

            st.subheader("Personal observations")

            st.info(
                f"Your highest spending category is **{top_category}**, "
                f"with total expenses of **{money(top_category_amount)}**."
            )

            st.info(
                f"Your most expensive payment mode by total value is "
                f"**{most_used_payment}**."
            )

            daily_spending = (
                expenses.groupby(expenses["date"].dt.date)["amount_inr"]
                .sum()
            )

            average_daily = daily_spending.mean()

            st.metric(
                "Average spending per active day",
                money(average_daily)
            )

            st.caption(
                "Average daily spending is calculated across days "
                "with at least one recorded expense."
            )

            st.divider()

            st.subheader("Monthly spending trend")

            monthly = (
                expenses.set_index("date")["amount_inr"]
                .resample("MS")
                .sum()
                .reset_index()
            )

            monthly["Month"] = monthly["date"].dt.strftime("%b %Y")

            fig = px.line(
                monthly,
                x="Month",
                y="amount_inr",
                markers=True,
                title="Your monthly expense trend"
            )

            st.plotly_chart(
                chart_layout(fig),
                width="stretch"
            )

            st.subheader("Category spending summary")

            st.dataframe(
                category_df.sort_values(
                    "Amount", ascending=False
                ),
                width="stretch",
                hide_index=True
            )

    elif page == "Financial Health":
        hero(
            "Financial Health Snapshot",
            "Understand your savings, spending and overall financial position."
        )

        if u.empty:
            empty_state(
                "Add income and expense entries to calculate your financial health."
            )

        else:
            # Calculate savings rate and expense ratio
            savings_rate = (balance / total_i * 100) if total_i > 0 else None
            expense_ratio = (total_e / total_i * 100) if total_i > 0 else None

            # Current month cash flow
            current_month = pd.Timestamp.today().to_period("M")

            monthly_income = ui[
                ui["date"].dt.to_period("M") == current_month
            ]["amount_inr"].sum()

            monthly_expenses = ue[
                ue["date"].dt.to_period("M") == current_month
            ]["amount_inr"].sum()

            monthly_cash_flow = monthly_income - monthly_expenses

            # Display financial metrics
            st.subheader("Your Financial Overview")

            a, b, c = st.columns(3)

            a.metric("Net Cash Flow", money(balance))
            b.metric(
                "Expense / Income",
                f"{expense_ratio:.1f}%" if expense_ratio is not None else "—"
            )
            c.metric(
                "Savings Rate",
                f"{savings_rate:.1f}%" if savings_rate is not None else "—"
            )

            st.divider()

            # Monthly cash flow
            st.subheader("Current Month Cash Flow")

            a, b, c = st.columns(3)

            a.metric("Monthly Income", money(monthly_income))
            b.metric("Monthly Expenses", money(monthly_expenses))
            c.metric("Monthly Balance", money(monthly_cash_flow))

            if monthly_cash_flow < 0:
                st.warning("Your expenses exceed your income this month.")
            elif monthly_income > 0:
                st.success("You have a positive cash flow this month.")
            else:
                st.info("No income has been recorded this month.")

            st.divider()

            # Financial Health Score
            st.subheader("Financial Health Score")

            if total_i <= 0:
                st.info(
                    "Add income transactions to calculate your "
                    "Financial Health Score."
                )

            else:
                # Savings score: maximum 40
                if savings_rate >= 20:
                    savings_score = 40
                elif savings_rate >= 10:
                    savings_score = 30
                elif savings_rate > 0:
                    savings_score = 20
                elif savings_rate >= -10:
                    savings_score = 10
                else:
                    savings_score = 0

                # Expense ratio score: maximum 40
                if expense_ratio <= 50:
                    expense_score = 40
                elif expense_ratio <= 70:
                    expense_score = 30
                elif expense_ratio <= 90:
                    expense_score = 20
                elif expense_ratio <= 100:
                    expense_score = 10
                else:
                    expense_score = 0

                # Positive cash flow score: maximum 20
                cashflow_score = 20 if balance > 0 else 0

                health_score = (
                    savings_score + expense_score + cashflow_score
                )

                # Bonus and penalty points, based on completed months only
                base_score = health_score
                adjustments = []

                last_month = current_month - 1
                expense_months = ue["date"].dt.to_period("M")
                last_spent = ue.loc[expense_months == last_month, "amount_inr"].sum()
                earlier_spent = ue.loc[expense_months == last_month - 1, "amount_inr"].sum()

                if last_spent > 0 and earlier_spent > 0:
                    trend = (last_spent - earlier_spent) / earlier_spent * 100

                    if trend <= -10:
                        adjustments.append((10, f"Spending fell {-trend:.1f}% last month"))
                    elif trend < 0:
                        adjustments.append((5, f"Spending fell {-trend:.1f}% last month"))
                    elif trend > 25:
                        adjustments.append((-10, f"Spending rose {trend:.1f}% last month"))
                    elif trend > 10:
                        adjustments.append((-5, f"Spending rose {trend:.1f}% last month"))

                saved_budgets, _ = load_budgets(current_user)
                budget = saved_budgets.get(str(last_month))

                if budget and last_spent > 0:
                    if last_spent <= budget:
                        adjustments.append((5, "Stayed within last month's budget"))
                    else:
                        adjustments.append((-5, "Exceeded last month's budget"))

                health_score = max(
                    0, min(100, base_score + sum(p for p, _ in adjustments))
                )

                st.metric(
                    "Your Financial Health Score",
                    f"{health_score}/100"
                )

                st.progress(health_score / 100)

                if health_score >= 80:
                    st.success("Strong financial position based on recorded data.")
                elif health_score >= 60:
                    st.info("Moderate financial position. Keep improving your savings.")
                elif health_score >= 40:
                    st.warning("Your spending and savings need attention.")
                else:
                    st.warning("Your current financial position needs improvement.")

                st.markdown("#### Bonus and penalty points")
                st.write(f"Base score: **{base_score}/100**")

                for points, reason in adjustments:
                    if points > 0:
                        st.success(f"Bonus +{points}: {reason}")
                    else:
                        st.error(f"Penalty {points}: {reason}")

                if not adjustments:
                    st.info(
                        "No bonus or penalty yet. Record expenses for the last two "
                        "completed months, or set a budget for last month."
                    )

                with st.expander("How is this score calculated?"):
                    st.write(
                        "Spending down 10% or more: +10. Down less than 10%: +5. "
                        "Up more than 10%: -5. Up more than 25%: -10."
                    )
                    st.write("Within last month's budget: +5. Over it: -5.")
                    st.write("The final score stays between 0 and 100.")
                    st.write("Savings Rate: Maximum 40 points")
                    st.write("Expense-to-Income Ratio: Maximum 40 points")
                    st.write("Positive Net Cash Flow: 20 points")
                    st.caption(
                        "This is an illustrative rule-based score, "
                        "not a standardized financial rating or credit score."
                    )

            st.caption(
                "Financial insights are calculated from your recorded "
                "transactions. Results may change as you add more data."
            )

    elif page == "Expense Comparison":
        hero(
            "Expense Comparison",
            "Compare your daily, weekly, monthly and yearly spending."
        )

        data = ue.dropna(subset=["date", "amount_inr"]).copy()

        if data.empty:
            empty_state("Add expense transactions to compare your spending.")

        else:
            view = st.radio(
                "View expenses by",
                ["Daily", "Weekly", "Monthly", "Yearly"],
                index=2,
                horizontal=True
            )

            code, label_format = {
                "Daily": ("D", "%d %b %Y"),
                "Weekly": ("W", "Week of %d %b %Y"),
                "Monthly": ("M", "%b %Y"),
                "Yearly": ("Y", "%Y")
            }[view]

            # Only periods that have records are listed
            totals = (
                data.groupby(data["date"].dt.to_period(code))["amount_inr"]
                .sum()
                .sort_index()
            )

            table = pd.DataFrame({
                "Period": [p.start_time.strftime(label_format) for p in totals.index],
                "Expenses": totals.values
            })
            table["Change"] = table["Expenses"].diff()
            table["Change (%)"] = table["Expenses"].pct_change() * 100

            latest = table.iloc[-1]

            a, b, c = st.columns(3)
            a.metric(f"Latest: {latest['Period']}", money(latest["Expenses"]))
            b.metric(f"{view} average", money(table["Expenses"].mean()))
            c.metric(
                "Change vs previous record",
                f"{latest['Change (%)']:+.1f}%"
                if pd.notna(latest["Change (%)"]) else "N/A"
            )

            fig = px.bar(
                table.tail(30),
                x="Period",
                y="Expenses",
                title=f"{view} expenses (latest 30 recorded periods)",
                color_discrete_sequence=["#7657F6"]
            )
            st.plotly_chart(chart_layout(fig), width="stretch")

            st.dataframe(table.round(2), width="stretch", hide_index=True)
            st.caption(
                "The latest period may still be in progress. Periods with no "
                "records are left out, not counted as zero."
            )

            st.divider()
            st.subheader("Month-wise comparison across years")

            data["Year"] = data["date"].dt.year.astype(str)
            data["Month"] = data["date"].dt.month

            by_month = (
                data.groupby(["Month", "Year"], as_index=False)["amount_inr"]
                .sum()
                .sort_values(["Month", "Year"])
            )
            by_month["Month name"] = pd.to_datetime(
                by_month["Month"], format="%m"
            ).dt.strftime("%b")

            fig = px.bar(
                by_month,
                x="Month name",
                y="amount_inr",
                color="Year",
                barmode="group",
                category_orders={"Month name": [
                    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
                    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
                ]},
                labels={"amount_inr": "Expenses (INR)", "Month name": "Month"}
            )
            st.plotly_chart(chart_layout(fig), width="stretch")

            st.subheader("Year-wise summary")

            yearly = data.groupby("Year").agg(
                Total=("amount_inr", "sum"),
                Months=("Month", "nunique")
            ).reset_index()
            yearly["Average per recorded month"] = (
                yearly["Total"] / yearly["Months"]
            )

            st.dataframe(yearly.round(2), width="stretch", hide_index=True)
            st.caption(
                "Years can have different numbers of recorded months, so compare "
                "the monthly average rather than only the total."
            )

    elif page == "Money Lessons":
        hero(
            "Money Lessons",
            "Short case studies of well-known investors, linked to your own records."
        )

        if total_i > 0:
            rate = balance / total_i * 100

            if rate >= 20:
                st.success(f"Your review: you have kept {rate:.1f}% of your recorded income. That is a strong habit.")
            elif rate > 0:
                st.info(f"Your review: you have kept {rate:.1f}% of your recorded income. Try raising it gradually.")
            else:
                st.warning("Your review: your recorded expenses use up all of your recorded income.")
        else:
            st.info("Add income and expenses to get a review of your savings habit.")

        case_studies = [
            (
                "Warren Buffett: live below your means",
                "One of the best-known investors in the world, he bought a house "
                "in Omaha in 1958 for about \\$31,500 and kept living in it for "
                "decades, even after becoming a billionaire.",
                "A rise in income does not have to mean a rise in spending."
            ),
            (
                "John Bogle: keep costs low",
                "He founded Vanguard in 1975 and launched one of the first index "
                "funds for ordinary investors, built around low fees.",
                "Small recurring costs add up, so review subscriptions and charges."
            ),
            (
                "Ronald Read: patience and consistency",
                "A janitor and petrol station worker in Vermont, he saved and "
                "invested for decades and left about \\$8 million when he died in 2014.",
                "Regular saving over a long time can matter more than a high salary."
            )
        ]

        for title, story, lesson in case_studies:
            with st.expander(title):
                st.write(story)
                st.markdown(f"**Lesson:** {lesson}")

        st.caption("For learning only. This is not investment advice.")

    elif page == "Download Reports":
        hero("Download Your Reports", "Export only your own transactions and personal summaries.")
        if u.empty: empty_state("No personal transactions to export yet.")
        else:
            st.download_button("Download transaction history (CSV)",u.to_csv(index=False).encode(),"finora_my_transactions.csv","text/csv",width="stretch")
            summary=pd.DataFrame({"Metric":["Total income","Total expenses","Net balance","Transaction count"],"Value":[total_i,total_e,balance,len(u)]})
            st.download_button("Download personal summary (CSV)",summary.to_csv(index=False).encode(),"finora_my_summary.csv","text/csv",width="stretch")
            st.dataframe(summary,width="stretch",hide_index=True)
   
    elif page == "Account Settings":
        hero(
            "Account Settings",
            "Manage your FINORA session and understand where your records live."
        )

        st.write(f"**Username:** {current_user}")
        st.write(
            f"**Personal database:** "
            f"`user_databases/{user_db_path(current_user).name}`"
        )
        st.write(f"**Saved transactions:** {len(u)}")

        # PROFILE INFORMATION
        st.divider()
        st.subheader("👤 Profile Information")

        col1, col2 = st.columns(2)

        with col1:
            st.text_input(
                "Username",
                value=current_user,
                disabled=True
            )

        with col2:
            st.text_input(
                "Account Status",
                value="Active",
                disabled=True
            )

        st.caption(
            "Your username is your unique FINORA account identifier."
        )

        st.info(
            "Each account has a separate SQLite database file. "
            "The Kaggle dataset is read separately and is never merged "
            "with personal records."
        )

        st.warning(
            "This is a local prototype. SQLite files are not encrypted at rest. "
            "Do not deploy publicly with real financial data without HTTPS, "
            "hardened authentication, encrypted storage, backups and "
            "server-side access controls."
        )

        # CHANGE PASSWORD
        st.divider()
        st.subheader("🔐 Change Password")

        with st.form("change_password_form", clear_on_submit=True):
            current_password = st.text_input(
                "Current Password",
                type="password"
            )
            new_password = st.text_input(
                "New Password",
                type="password"
            )
            confirm_password = st.text_input(
                "Confirm New Password",
                type="password"
            )

            submitted = st.form_submit_button(
                "Update Password",
                width="stretch"
            )

            if submitted:
                if not current_password or not new_password or not confirm_password:
                    st.error("Please fill in all password fields.")

                elif new_password != confirm_password:
                    st.error("New passwords do not match.")

                else:
                    success, message = change_user_password(
                        current_user,
                        current_password,
                        new_password
                    )

                    if success:
                        st.success(message)
                    else:
                        st.error(message)

        # ACCOUNT ACTIVITY
        st.divider()
        st.subheader("📅 Account Activity")

        with connect(AUTH_DB) as con:
            account = con.execute(
                "SELECT created_at FROM users WHERE username=?",
                (current_user,)
            ).fetchone()

        if account and account[0]:
            st.write(f"**Member since:** {account[0]}")
        else:
            st.write("Account creation date unavailable.")

        # ACCOUNT STATISTICS
        st.divider()
        st.subheader("📊 Account Statistics")

        with connect(user_db_path(current_user)) as con:
            stats = con.execute("""
                SELECT
                    COUNT(CASE WHEN transaction_type = 'income' THEN 1 END),
                    COUNT(CASE WHEN transaction_type = 'expense' THEN 1 END),
                    COALESCE(SUM(CASE WHEN transaction_type = 'income'
                        THEN amount_inr ELSE 0 END), 0),
                    COALESCE(SUM(CASE WHEN transaction_type = 'expense'
                        THEN amount_inr ELSE 0 END), 0)
                FROM transactions
            """).fetchone()

        income_count, expense_count, total_income, total_expense = stats

        c1, c2 = st.columns(2)
        c1.metric("Income Transactions", income_count)
        c2.metric("Expense Transactions", expense_count)

        c3, c4 = st.columns(2)
        c3.metric("Total Income", f"₹{total_income:,.2f}")
        c4.metric("Total Expenses", f"₹{total_expense:,.2f}")

        # DOWNLOAD PERSONAL DATA
        st.divider()
        st.subheader("📥 Download Personal Data")

        st.write(
            "Export your personal transactions for backup "
            "or use in external spreadsheet applications."
        )

        personal_data = load_user_data(current_user)

        if not personal_data.empty:
            csv_data = personal_data.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="Download Transactions CSV",
                data=csv_data,
                file_name=f"finora_transactions_{current_user}.csv",
                mime="text/csv",
                width="stretch"
            )
        else:
            st.info("No transactions available to export.")

        # DOWNLOAD ACCOUNT SUMMARY
        st.divider()
        st.subheader("📄 Download Account Summary")

        if account and account[0]:
            pdf_data = generate_account_pdf(
                current_user,
                (
                    income_count,
                    expense_count,
                    f"INR {total_income:,.2f}",
                    f"INR {total_expense:,.2f}"
                ),
                account[0]
            )

            st.download_button(
                label="Download Account Summary PDF",
                data=pdf_data,
                file_name=f"FINORA_Account_Summary_{current_user}.pdf",
                mime="application/pdf",
                width="stretch"
            )

        # FULL ACCOUNT BACKUP
        st.divider()
        st.subheader("💾 Full Account Backup")

        st.write(
            "Download a complete backup of your personal database, "
            "including transactions and budget records."
        )

        backup_path = user_db_path(current_user)

        if backup_path.exists():

            with open(backup_path, "rb") as backup_file:
                backup_data = backup_file.read()

            st.download_button(
                label="Download Full Database Backup",
                data=backup_data,
                file_name=f"FINORA_Backup_{current_user}.db",
                mime="application/octet-stream",
                width="stretch"
            )

        else:
            st.error("Your personal database backup file could not be found.")
        # PERSONAL DATA MANAGEMENT
        st.divider()
        st.subheader("🗑️ Personal Data Management")

        st.write(
            "Manage the personal transaction records stored in your account."
        )

        st.warning(
            "Deleting all transactions is permanent. "
            "Download a database backup before proceeding."
        )

        confirm_delete_all = st.checkbox(
            "I understand that all my personal transactions will be permanently deleted.",
            key="confirm_delete_all_transactions"
        )

        if st.button(
            "Delete All My Transactions",
            type="primary",
            disabled=not confirm_delete_all,
            width="stretch"
        ):
            try:
                with connect(user_db_path(current_user)) as con:
                    con.execute("DELETE FROM transactions")

                st.success("All your personal transactions have been deleted.")
                st.rerun()

            except Exception as e:
                st.error(f"Unable to delete transactions: {e}")
        # RESTORE ACCOUNT BACKUP
        st.divider()
        st.subheader("♻️ Restore Account Backup")

        st.warning(
            "Restoring a backup will replace your current personal database. "
            "Download your current backup before proceeding."
        )

        uploaded_backup = st.file_uploader(
            "Upload FINORA Database Backup",
            type=["db"],
            key="restore_backup"
        )

        confirm_restore = st.checkbox(
            "I understand that restoring will replace my current personal data."
        )

        if st.button(
            "Restore Database Backup",
            width="stretch"
        ):

            if uploaded_backup is None:
                st.error("Please upload a database backup first.")

            elif not confirm_restore:
                st.error("Please confirm before restoring.")

            elif not validate_finora_backup(uploaded_backup):
                st.error("Invalid or corrupted FINORA database backup.")

            else:
                try:
                    backup_path = user_db_path(current_user)

                    with open(backup_path, "wb") as file:
                        file.write(uploaded_backup.getvalue())

                    st.success("Personal database restored successfully!")
                    st.rerun()

                except Exception as e:
                    st.error(f"Restore failed: {e}")

        # LOGOUT
        st.divider()
        st.subheader("🚪 Logout")

        st.write("Securely end your current FINORA session.")

        if st.button(
            "Logout",
            type="primary",
            width="stretch"
        ):
            st.session_state.pop("logged_in_user", None)
            st.rerun()

        # FOOTER
        st.divider()

        st.markdown(
            "<div style='text-align:center;color:#8887A5;font-size:12px'>"
            "💎 FINORA · Personal Finance Intelligence · "
            "Python · Pandas · Plotly · Streamlit · SQLite"
            "</div>",
            unsafe_allow_html=True
        )