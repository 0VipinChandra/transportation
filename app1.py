"""
app1.py: Streamlit UI for the exported delivery-delay risk model.

Self-contained: it only needs the files written by the notebook (Step 20):
    models/delay_model.pkl      trained pipeline (preprocessing + model), pickled
    models/metadata.json        metrics, dropdown options, historical statistics
    models/sample_orders.csv    template for batch scoring

Run:  streamlit run app1.py
"""
import calendar
import json
import pickle
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

MODEL_DIR = Path(__file__).parent / "models"
MODEL_FILE = MODEL_DIR / "delay_model.pkl"

st.set_page_config(page_title="Delivery Risk Playground", page_icon="📦", layout="wide")


def r3(v):
    """3 decimals, rounding halves up (0.7715 -> 0.772), as in the report; '{:.3f}' would give 0.771."""
    return str(Decimal(str(v)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


# ------------------------------------------------------------------ load artefacts
@st.cache_resource
def load_model():
    with open(MODEL_FILE, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_metadata():
    return json.loads((MODEL_DIR / "metadata.json").read_text())


if not MODEL_FILE.exists():
    st.error("Model not found. Run the notebook (Step 20) to export models/delay_model.pkl first.")
    st.stop()

model = load_model()
meta = load_metadata()
FEATURES = meta["features"]
OPTS = meta["categorical_options"]
RANGES = meta["numeric_ranges"]
MODES = meta["by_shipping_mode"]
OVERALL = meta["overall_late_rate"]
COLORS = {"Low": "#2e8b57", "Medium": "#e0a100", "High": "#c0392b"}
CUTOFF = meta.get("same_day_cutoff_hour", 12)
DAYS_SHARE = meta.get("actual_days_share_by_mode")   # {mode: {actual days: share of orders}}
IMP = meta.get("feature_importance", {})


def imp_label(name: str, feature: str) -> str:
    """Input label with the feature's share of the model's importance."""
    if feature not in IMP:
        return name
    return f"{name} ({IMP[feature]:.1%})" if IMP[feature] >= 0.001 else f"{name} (<0.1%)"


def risk_for_promise(mode: str, promise: int, hour: int) -> float:
    """Historical chance that an order in `mode` takes longer than `promise` days."""
    if mode == "Same Day":   # actual days are fixed by the noon cut-off
        return float((1 if hour >= CUTOFF else 0) > promise)
    return float(sum(v for d, v in DAYS_SHARE[mode].items() if int(d) > promise))


# ------------------------------------------------------------------ helpers
def risk_band(p: float) -> str:
    return "High" if p >= 0.70 else ("Medium" if p >= 0.40 else "Low")


def predict(df: pd.DataFrame):
    return model.predict_proba(df[FEATURES])[:, 1]


def what_if_modes(order: pd.DataFrame) -> pd.DataFrame:
    """Same order re-scored under each shipping mode with that mode's standard promise."""
    rows = []
    for mode, info in MODES.items():
        alt = order.copy()
        alt["Shipping Mode"] = mode
        alt["Days for shipment (scheduled)"] = info["scheduled_days"]
        rows.append({"Shipping Mode": mode, "Promised days": info["scheduled_days"],
                     "Predicted risk": float(predict(alt)[0]),
                     "Historical late rate": info["late_rate"]})
    return pd.DataFrame(rows).sort_values("Predicted risk").reset_index(drop=True)


def recommendations(order: pd.DataFrame, p: float) -> list[tuple[str, str, str]]:
    """Return (priority, action, reason) tuples."""
    o, recs, band = order.iloc[0], [], risk_band(p)
    mode = o["Shipping Mode"]

    wi = what_if_modes(order)
    best = wi.iloc[0]
    if best["Shipping Mode"] != mode and p - best["Predicted risk"] >= 0.10:
        recs.append(("High", f"Switch shipping mode to **{best['Shipping Mode']}**",
                     f"Risk drops from {p:.0%} to {best['Predicted risk']:.0%}."))

    m = MODES[mode]
    if mode == "Same Day":
        if int(o["order_hour"]) >= CUTOFF and o["Days for shipment (scheduled)"] < 1:
            recs.append(("High", "Promise **next-day** delivery, or take Same Day orders only **before noon**",
                         f"Every Same Day order placed at {CUTOFF}:00 or later arrived the next day; "
                         "orders placed before noon arrived the same day."))
    elif m["p90_actual_days"] > o["Days for shipment (scheduled)"]:
        recs.append(("High" if band == "High" else "Medium",
                     f"Promise **{m['p90_actual_days']:.0f} day{'s' if m['p90_actual_days'] != 1 else ''}** "
                     f"instead of {int(o['Days for shipment (scheduled)'])}",
                     f"90% of {mode} orders arrive within {m['p90_actual_days']:.0f} days "
                     f"(average {m['avg_actual_days']:.1f})."))

    recs.append({
        "High": ("High", "**Notify the customer** and flag the order for daily tracking",
                 "Early communication reduces dissatisfaction."),
        "Medium": ("Medium", "Add the order to the **watch-list**", "Review again at dispatch."),
        "Low": ("Low", "**Process normally**", "No extra intervention needed."),
    }[band])
    rank = {"High": 0, "Medium": 1, "Low": 2}
    return sorted(recs, key=lambda x: rank[x[0]])


# ------------------------------------------------------------------ sidebar inputs
# A wider, tighter sidebar so all 16 inputs fit on one screen in two columns.
st.markdown("""
<style>
section[data-testid="stSidebar"] { width: 520px !important; min-width: 520px !important; }
section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] { height: 1.2rem; padding-top: 0.2rem; }
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding-top: 0; padding-bottom: 0.5rem; }
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 0.3rem; }
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] { min-height: 1.2rem; margin-bottom: 0.1rem; }
section[data-testid="stSidebar"] h2 { padding: 0; font-size: 1.25rem; line-height: 1.3; }
section[data-testid="stSidebar"] [data-testid="stHeading"] [data-testid="stMarkdownContainer"],
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { margin-bottom: 0 !important; }
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { margin-bottom: 0; }
</style>
""", unsafe_allow_html=True)

FEATURE_HELP = {
    "Shipping Mode": "Service level: Same Day, First Class, Second Class or Standard Class.",
    "Days for shipment (scheduled)": "Delivery days promised to the customer.",
    "order_hour": f"Hour the order was placed. Same Day orders placed at {CUTOFF}:00 or later arrive the next day.",
    "Type": "How the customer pays.",
    "Order Region": "Region the order is shipped to.",
    "Market": "Destination market. Starts at the market of the chosen region.",
    "Category Name": "Product category of the order line.",
    "Department Name": "Store department. Starts at the department of the chosen category.",
    "Customer Segment": "Consumer, Corporate or Home Office.",
    "order_month": "Month the order was placed.",
    "order_weekday": "Day of the week the order was placed.",
    "Order Item Quantity": "Units in the order line (1 to 5 in the data).",
    "Order Item Product Price": "Price of one unit, in US dollars.",
    "Sales": "Order line value before discount. Starts at unit price × quantity.",
    "Order Item Discount Rate": "Discount on the order line, 0 to 0.25 (25%).",
    "Order Item Profit Ratio": "Profit as a share of the line value; negative means a loss.",
}


def hlp(feature: str, extra: str = "") -> str:
    return f"{FEATURE_HELP[feature]}{extra} Model feature: `{feature}`."


def rng(feature: str) -> tuple[float, float, float]:
    r = RANGES[feature]
    return float(r["min"]), float(r["max"]), float(r["median"])


st.sidebar.header("📝 Order details")
st.sidebar.caption(f"All {len(FEATURES)} model features, most important first (importance in brackets).")

r = st.sidebar.columns(2)
ship_mode = r[0].selectbox(imp_label("Shipping mode", "Shipping Mode"), OPTS["Shipping Mode"],
                           index=OPTS["Shipping Mode"].index("Standard Class"), help=hlp("Shipping Mode"))
std_sched = int(MODES[ship_mode]["scheduled_days"])
# The key depends on the mode, so the promise resets to the mode's standard when the mode changes.
sched = int(r[1].number_input(
    imp_label("Promised days", "Days for shipment (scheduled)"), 0, 10, std_sched, 1,
    key=f"sched_{ship_mode}", disabled=DAYS_SHARE is None,
    help=hlp("Days for shipment (scheduled)",
             f" Standard for {ship_mode}: {std_sched} day(s). Change it to test a new delivery promise.")))
custom_promise = sched != std_sched

r = st.sidebar.columns(2)
order_hour = r[0].selectbox(imp_label("Order hour", "order_hour"), list(range(24)), index=10,
                            format_func=lambda h: f"{h:02d}:00", help=hlp("order_hour"))
payment = r[1].selectbox(imp_label("Payment type", "Type"), OPTS["Type"], help=hlp("Type"))

r = st.sidebar.columns(2)
region = r[0].selectbox(imp_label("Region", "Order Region"), OPTS["Order Region"],
                        index=OPTS["Order Region"].index("Western Europe")
                        if "Western Europe" in OPTS["Order Region"] else 0, help=hlp("Order Region"))
mkt_default = meta["region_to_market"].get(region, OPTS["Market"][0])
market = r[1].selectbox(imp_label("Market", "Market"), OPTS["Market"],
                        index=OPTS["Market"].index(mkt_default), key=f"market_{region}",
                        help=hlp("Market", f" {region} is in {mkt_default}."))

r = st.sidebar.columns(2)
category = r[0].selectbox(imp_label("Category", "Category Name"), OPTS["Category Name"],
                          index=OPTS["Category Name"].index("Cleats")
                          if "Cleats" in OPTS["Category Name"] else 0, help=hlp("Category Name"))
dept_default = meta["category_to_department"].get(category, OPTS["Department Name"][0])
department = r[1].selectbox(imp_label("Department", "Department Name"), OPTS["Department Name"],
                            index=OPTS["Department Name"].index(dept_default), key=f"dept_{category}",
                            help=hlp("Department Name", f" {category} belongs to {dept_default.strip()}."))

r = st.sidebar.columns(2)
segment = r[0].selectbox(imp_label("Segment", "Customer Segment"), OPTS["Customer Segment"],
                         help=hlp("Customer Segment"))
today = date.today()
month = r[1].selectbox(imp_label("Month", "order_month"), list(range(1, 13)), index=today.month - 1,
                       format_func=lambda m: calendar.month_name[m], help=hlp("order_month"))

r = st.sidebar.columns(2)
weekday = r[0].selectbox(imp_label("Weekday", "order_weekday"), list(range(7)), index=today.weekday(),
                         format_func=lambda d: calendar.day_name[d], help=hlp("order_weekday"))
q_lo, q_hi, _ = rng("Order Item Quantity")
qty = int(r[1].number_input(imp_label("Quantity", "Order Item Quantity"), int(q_lo), int(q_hi), 1, 1,
                            help=hlp("Order Item Quantity")))

r = st.sidebar.columns(2)
p_lo, p_hi, p_med = rng("Order Item Product Price")
price = r[0].number_input(imp_label("Unit price $", "Order Item Product Price"), round(p_lo, 2), round(p_hi, 2),
                          round(p_med, 2), 1.0, format="%.2f",
                          help=hlp("Order Item Product Price", f" Range in the data: {p_lo:.2f} to {p_hi:.2f}."))
sales = r[1].number_input(imp_label("Sales $", "Sales"), 0.0, round(p_hi * q_hi, 2), round(price * qty, 2), 1.0,
                          format="%.2f", key=f"sales_{price}_{qty}", help=hlp("Sales"))

r = st.sidebar.columns(2)
d_lo, d_hi, _ = rng("Order Item Discount Rate")
discount = r[0].number_input(imp_label("Discount rate", "Order Item Discount Rate"), round(d_lo, 2),
                             round(d_hi, 2), 0.10, 0.01, format="%.2f", help=hlp("Order Item Discount Rate"))
f_lo, f_hi, _ = rng("Order Item Profit Ratio")
profit = r[1].number_input(imp_label("Profit ratio", "Order Item Profit Ratio"), round(f_lo, 2), round(f_hi, 2),
                           0.25, 0.01, format="%.2f", help=hlp("Order Item Profit Ratio"))

order = pd.DataFrame([{
    "Shipping Mode": ship_mode, "Type": payment, "Customer Segment": segment,
    "Market": market, "Order Region": region, "Department Name": department,
    "Category Name": category, "Days for shipment (scheduled)": sched,
    "Order Item Quantity": qty, "Order Item Product Price": price,
    "Order Item Discount Rate": discount, "Sales": sales,
    "Order Item Profit Ratio": profit, "order_month": month,
    "order_weekday": weekday, "order_hour": order_hour,
}])[FEATURES]

# Each mode always carried one fixed promise in the training data, so the model cannot judge
# any other promise. For a custom promise the risk comes from historical transit times instead.
model_order = order.assign(**{"Days for shipment (scheduled)": std_sched})
model_prob = float(predict(model_order)[0])
prob = risk_for_promise(ship_mode, sched, order_hour) if custom_promise else model_prob
band = risk_band(prob)

# ------------------------------------------------------------------ main page
st.title("📦 Delivery Delay Risk Playground")
st.caption(f"Model: **{meta['best_model']}** · test ROC-AUC "
           f"{r3(meta['metrics'][meta['best_model']]['roc_auc'])} (test orders never seen in training) · "
           f"trained on {meta['n_train']:,} DataCo order lines · uses only information known before shipment")

tab1, tab2, tab3, tab4 = st.tabs(["🎯 Risk prediction", "🔁 What-if analysis",
                                  "📂 Batch scoring", "📈 Model performance"])

with tab1:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Late-delivery probability", f"{prob:.1%}",
              help="From historical transit times (custom promise)" if custom_promise else "From the XGBoost model")
    k2.metric("Risk band", band)
    k3.metric(f"Historical late rate ({ship_mode})", f"{MODES[ship_mode]['late_rate']:.0%}")
    k4.metric("Overall late rate", f"{OVERALL:.0%}")

    if custom_promise:
        st.warning(
            f"**Custom promise: {sched} day{'s' if sched != 1 else ''}** (standard for {ship_mode}: {std_sched}). "
            f"The model only ever saw {std_sched} day{'s' if std_sched != 1 else ''} for this mode, so the risk "
            f"shown is the share of past {ship_mode} orders that took longer than {sched} "
            f"day{'s' if sched != 1 else ''}. Model estimate at the standard promise: {model_prob:.1%}.")

    left, right = st.columns([1, 1.3])
    with left:
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=prob * 100, number={"suffix": "%", "valueformat": ".1f"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": COLORS[band]},
                   "steps": [{"range": [0, 40], "color": "#e8f5ee"},
                             {"range": [40, 70], "color": "#fdf3d8"},
                             {"range": [70, 100], "color": "#f8e1de"}]}))
        fig.update_layout(height=280, margin=dict(l=20, r=20, t=30, b=0))
        st.plotly_chart(fig, width="stretch")
    with right:
        st.subheader("Recommended preventive actions")
        icon = {"High": "🔴", "Medium": "🟠", "Low": "🟢"}
        for pr, action, reason in recommendations(order, prob):
            st.markdown(f"{icon[pr]} {action}  \n<span style='color:grey'>{reason}</span>",
                        unsafe_allow_html=True)

    st.info("**What drives the risk?** In this data, lateness is decided by the shipping mode's "
            "promise (First Class promises 1 day but always takes 2) and, for Same Day, by the "
            f"{CUTOFF}:00 order cut-off. Second and Standard Class orders take 2–6 days at random, "
            "so for them the risk is the mode's historical late rate.")

    with st.expander("Show the exact input sent to the model"):
        st.dataframe(model_order, hide_index=True, width="stretch")

with tab2:
    st.subheader("Which shipping mode is safest for this order?")
    wi = what_if_modes(order)
    fig = px.bar(wi, x="Shipping Mode", y="Predicted risk", text_auto=".0%",
                 color="Predicted risk", color_continuous_scale="RdYlGn_r", range_color=[0, 1])
    fig.update_layout(yaxis_tickformat=".0%", height=360, coloraxis_showscale=False)
    st.plotly_chart(fig, width="stretch")

    st.subheader("Why are some modes so risky? Promised vs actual days")
    hist = pd.DataFrame([{"Shipping Mode": m, "Promised days": v["scheduled_days"],
                          "Average actual days": round(v["avg_actual_days"], 2),
                          "90% of orders arrive within": v["p90_actual_days"]}
                         for m, v in MODES.items()])
    fig = px.bar(hist.melt(id_vars="Shipping Mode", var_name="Measure", value_name="Days"),
                 x="Shipping Mode", y="Days", color="Measure", barmode="group", height=340)
    st.plotly_chart(fig, width="stretch")
    st.caption("When the actual days exceed the promised days, the order counts as late. "
               "Quoting a realistic promise (the 90% value) is a preventive action "
               "that doesn't need a faster carrier.")

with tab3:
    st.write("Upload a CSV with the model's feature columns to score many orders at once.")
    st.download_button("⬇️ Download template (25 sample orders)",
                       (MODEL_DIR / "sample_orders.csv").read_bytes(), "sample_orders.csv")
    file = st.file_uploader("Orders CSV", type="csv")
    if file:
        data = pd.read_csv(file, encoding="latin-1")
        if "order date (DateOrders)" in data.columns and "order_month" not in data.columns:
            dt = pd.to_datetime(data["order date (DateOrders)"], format="%m/%d/%Y %H:%M", errors="coerce")
            data["order_month"], data["order_weekday"], data["order_hour"] = dt.dt.month, dt.dt.weekday, dt.dt.hour
        missing = [c for c in FEATURES if c not in data.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            data["late_probability"] = predict(data)
            data["risk_band"] = data["late_probability"].apply(risk_band)
            data = data.sort_values("late_probability", ascending=False)
            c1, c2, c3 = st.columns(3)
            c1.metric("Orders", f"{len(data):,}")
            c2.metric("High risk", f"{(data['risk_band'] == 'High').sum():,}")
            c3.metric("Average risk", f"{data['late_probability'].mean():.0%}")
            st.plotly_chart(px.histogram(data, x="late_probability", nbins=20, color="risk_band",
                                         color_discrete_map=COLORS, height=300), width="stretch")
            st.dataframe(data[["late_probability", "risk_band"] + FEATURES], hide_index=True,
                         width="stretch")
            st.download_button("⬇️ Download results", data.to_csv(index=False).encode(),
                               "scored_orders.csv")

with tab4:
    st.subheader("Model comparison on the test set")
    st.dataframe(pd.DataFrame(meta["metrics"]).T.style.format(r3)
                 .highlight_max(color="#d4edda"), width="stretch")
    st.caption(f"Test orders were split **by order**, so no line of a test order was seen in training. "
               f"5-fold grouped cross-validated ROC-AUC: {r3(meta['cv_roc_auc_mean'])} ± "
               f"{r3(meta['cv_roc_auc_std'])}. The two 'Rule' rows use no machine learning.")
    st.subheader("Performance inside each shipping mode")
    pm = pd.DataFrame(meta["performance_by_mode"]).T
    pm.columns = ["Test order lines", "Late rate", "Accuracy", "ROC-AUC within mode"]
    st.dataframe(pm, width="stretch")
    st.caption("A within-mode ROC-AUC of about 0.5 means the other inputs cannot separate late "
               "from on-time orders: the outcome is decided by the mode (and the Same Day cut-off).")
    a, b = st.columns(2)
    with a:
        fi = pd.Series(meta["feature_importance"]).sort_values()
        st.plotly_chart(px.bar(x=fi.values, y=fi.index, orientation="h", height=450,
                               labels={"x": "Importance", "y": ""}, title="Feature importance"),
                        width="stretch")
    with b:
        cm = meta["confusion_matrix"]
        st.plotly_chart(px.imshow(cm, text_auto=",", color_continuous_scale="Blues", height=450,
                                  x=["Pred: on time", "Pred: late"], y=["Actual: on time", "Actual: late"],
                                  title="Confusion matrix"), width="stretch")
