"""Streamlit web app: predict supply-chain delivery risk before shipment
and recommend preventive actions.

Run locally:  streamlit run app.py
"""
import calendar
import json
import pickle
from datetime import date

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import FEATURES, META_PATH, MODEL_PATH, SAMPLE_PATH
from src.data_prep import prepare_input
from src.recommend import recommend, risk_band, risk_for_promise, what_if_shipping

st.set_page_config(page_title="Delivery Delay Risk Predictor", page_icon="🚚", layout="wide")

BAND_COLOR = {"Low": "#2e8b57", "Medium": "#e0a100", "High": "#c0392b"}


@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_meta():
    return json.loads(META_PATH.read_text())


model, meta = load_model(), load_meta()
opts, ranges = meta["categorical_options"], meta["numeric_ranges"]
modes = meta["by_shipping_mode"]
IMP = meta.get("feature_importance", {})
HAS_DAYS_SHARE = "actual_days_share_by_mode" in meta

# Every model feature: (input label in the app, plain-language meaning).
FEATURE_INFO = {
    "Shipping Mode": ("Shipping mode", "Service level: Same Day, First Class, Second Class or Standard Class."),
    "Days for shipment (scheduled)": ("Promised shipping days", "Delivery days promised to the customer. "
                                      "Each mode has a standard promise."),
    "order_hour": ("Order hour", "Hour the order was placed (0-23). Same Day orders placed from 12:00 "
                   "arrive the next day."),
    "Order Region": ("Destination region", "Region the order is shipped to."),
    "Category Name": ("Product category", "Product category of the order line."),
    "Type": ("Payment type", "How the customer pays: DEBIT, TRANSFER, CASH or PAYMENT."),
    "Market": ("Market", "Destination market (continent group). Set from the region by default."),
    "Department Name": ("Department", "Store department of the product. Set from the category by default."),
    "Customer Segment": ("Customer segment", "Consumer, Corporate or Home Office."),
    "order_month": ("Order month", "Month the order was placed."),
    "order_weekday": ("Order weekday", "Day of the week the order was placed."),
    "Order Item Product Price": ("Unit price ($)", "Price of one unit, in US dollars."),
    "Order Item Discount Rate": ("Discount rate", "Discount on the order line, from 0 to 25%."),
    "Sales": ("Sales: line value ($)", "Order line value before discount; unit price × quantity by default."),
    "Order Item Profit Ratio": ("Profit ratio", "Profit as a share of the line value (negative = a loss)."),
    "Order Item Quantity": ("Quantity", "Number of units in the order line."),
}
assert set(FEATURE_INFO) == set(FEATURES), "FEATURE_INFO must describe every model feature"


def lbl(feature: str) -> str:
    """Input label with the feature's share of the model's importance."""
    name = FEATURE_INFO[feature][0]
    if feature not in IMP:
        return name
    return f"{name} ({IMP[feature]:.1%})" if IMP[feature] >= 0.001 else f"{name} (<0.1%)"


def hlp(feature: str, extra: str = "") -> str:
    return f"Model feature `{feature}`. {FEATURE_INFO[feature][1]}{extra}"


def rng(feature: str) -> tuple[float, float, float]:
    r = ranges[feature]
    return float(r["min"]), float(r["max"]), float(r["median"])


def gauge(p: float) -> go.Figure:
    band = risk_band(p)
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=round(p * 100, 1),
        number={"suffix": "%"},
        title={"text": f"Late-delivery risk: <b>{band}</b>"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": BAND_COLOR[band]},
            "steps": [{"range": [0, 40], "color": "#e8f5ee"},
                      {"range": [40, 70], "color": "#fdf3d8"},
                      {"range": [70, 100], "color": "#f8e1de"}],
        }))
    fig.update_layout(height=260, margin=dict(l=20, r=20, t=60, b=10))
    return fig


# ---------------------------------------------------------------- header
st.title("🚚 Supply Chain Delivery Delay Risk Predictor")
st.caption(
    "Predicts whether an order will be delivered late **before it ships**, using only "
    "information available at order time, and recommends preventive actions. "
    f"Model: **{meta['best_model']}**, trained on {meta['n_train']:,} DataCo orders "
    f"(test ROC-AUC {meta['metrics'][meta['best_model']]['roc_auc']:.3f})."
)

tab_pred, tab_batch, tab_insight, tab_about = st.tabs(
    ["🔮 Predict an order", "📦 Batch scoring", "📊 Model insights", "ℹ️ About"])

# ---------------------------------------------------------------- single order
with tab_pred:
    with st.expander(f"ℹ️ The {len(FEATURES)} features the model uses (all can be set below)"):
        st.dataframe(pd.DataFrame([
            {"Model feature": f, "Input below": FEATURE_INFO[f][0], "Meaning": FEATURE_INFO[f][1],
             "Importance": IMP.get(f, 0.0)}
            for f in sorted(FEATURES, key=lambda f: -IMP.get(f, 0.0))
        ]).style.format({"Importance": "{:.1%}"}), width="stretch", hide_index=True)
        st.caption("Importance is each feature's share of the model's total importance. Shipping mode, "
                   "the promise and the order hour decide almost all of the risk; the other features "
                   "barely change the prediction.")

    st.caption("Set every feature of the order. The number in brackets is the feature's share of the "
               "model's importance; hover over ⓘ to see the model column name. The risk updates as you type.")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**🚚 Shipping**")
        ship_mode = st.selectbox(lbl("Shipping Mode"), opts["Shipping Mode"],
                                 index=opts["Shipping Mode"].index("Standard Class")
                                 if "Standard Class" in opts["Shipping Mode"] else 0,
                                 help=hlp("Shipping Mode"))
        std_sched = int(modes[ship_mode]["scheduled_days"])
        sched = int(st.number_input(
            lbl("Days for shipment (scheduled)"), 0, 10, std_sched, key=f"sched_{ship_mode}",
            disabled=not HAS_DAYS_SHARE,
            help=hlp("Days for shipment (scheduled)", f" Standard for {ship_mode}: {std_sched} day(s). "
                     "Standards: " + ", ".join(f"{m} {v['scheduled_days']}" for m, v in modes.items()) + ".")))
        st.markdown("**🌍 Destination**")
        region = st.selectbox(lbl("Order Region"), opts["Order Region"], help=hlp("Order Region"))
        mkt_default = meta["region_to_market"].get(region, opts["Market"][0])
        market = st.selectbox(lbl("Market"), opts["Market"], index=opts["Market"].index(mkt_default),
                              key=f"market_{region}", help=hlp("Market", f" {region} is in {mkt_default}."))
    with c2:
        st.markdown("**📦 Product**")
        category = st.selectbox(lbl("Category Name"), opts["Category Name"], help=hlp("Category Name"))
        dept_default = meta["category_to_department"].get(category, opts["Department Name"][0])
        department = st.selectbox(lbl("Department Name"), opts["Department Name"],
                                  index=opts["Department Name"].index(dept_default),
                                  key=f"dept_{category}",
                                  help=hlp("Department Name", f" {category} belongs to {dept_default.strip()}."))
        q_lo, q_hi, _ = rng("Order Item Quantity")
        qty = int(st.number_input(lbl("Order Item Quantity"), int(q_lo), int(q_hi), 1,
                                  help=hlp("Order Item Quantity", f" Range in the data: {q_lo:.0f}-{q_hi:.0f}.")))
        p_lo, p_hi, p_med = rng("Order Item Product Price")
        price = st.number_input(lbl("Order Item Product Price"), round(p_lo, 2), round(p_hi, 2),
                                round(p_med, 2), step=1.0, format="%.2f",
                                help=hlp("Order Item Product Price",
                                         f" Range in the data: ${p_lo:.2f}-${p_hi:.2f}."))
        sales_default = round(price * qty, 2)
        sales = st.number_input(lbl("Sales"), 0.0, round(p_hi * q_hi, 2), sales_default, step=1.0,
                                format="%.2f", key=f"sales_{price}_{qty}", help=hlp("Sales"))
        d_lo, d_hi, d_med = rng("Order Item Discount Rate")
        discount = st.slider(lbl("Order Item Discount Rate"), round(d_lo, 2), round(d_hi, 2),
                             round(d_med, 2), 0.01, help=hlp("Order Item Discount Rate"))
        r_lo, r_hi, r_med = rng("Order Item Profit Ratio")
        profit_ratio = st.slider(lbl("Order Item Profit Ratio"), round(r_lo, 2), round(r_hi, 2),
                                 round(r_med, 2), 0.01, help=hlp("Order Item Profit Ratio"))
    with c3:
        st.markdown("**👤 Customer & payment**")
        pay = st.selectbox(lbl("Type"), opts["Type"], help=hlp("Type"))
        segment = st.selectbox(lbl("Customer Segment"), opts["Customer Segment"], help=hlp("Customer Segment"))
        st.markdown("**🕒 Order date & time**")
        today = date.today()
        month = st.selectbox(lbl("order_month"), list(range(1, 13)), index=today.month - 1,
                             format_func=lambda m: calendar.month_name[m], help=hlp("order_month"))
        weekday = st.selectbox(lbl("order_weekday"), list(range(7)), index=today.weekday(),
                               format_func=lambda d: calendar.day_name[d], help=hlp("order_weekday"))
        hour = st.slider(lbl("order_hour"), 0, 23, 12, format="%d:00", help=hlp("order_hour"))

    order = pd.DataFrame([{
        "Shipping Mode": ship_mode, "Type": pay, "Customer Segment": segment,
        "Market": market, "Order Region": region, "Department Name": department,
        "Category Name": category, "Days for shipment (scheduled)": sched,
        "Order Item Quantity": qty, "Order Item Product Price": price,
        "Order Item Discount Rate": discount, "Sales": sales,
        "Order Item Profit Ratio": profit_ratio,
        "order_month": month, "order_weekday": weekday, "order_hour": hour,
    }])[FEATURES]
    # The model only saw each mode's standard promise, so it always scores that one.
    model_order = order.assign(**{"Days for shipment (scheduled)": std_sched})
    model_p = float(model.predict_proba(model_order)[:, 1][0])
    custom_promise = HAS_DAYS_SHARE and sched != std_sched
    p = risk_for_promise(ship_mode, sched, hour, meta) if custom_promise else model_p

    st.divider()
    left, right = st.columns([1, 1.4])
    with left:
        st.plotly_chart(gauge(p), width="stretch")
        band = risk_band(p)
        msg = {"High": st.error, "Medium": st.warning, "Low": st.success}[band]
        msg(f"This order is **{band.lower()} risk**: {p:.0%} probability of late delivery.")
        if custom_promise:
            st.warning(
                f"You changed the promise from the {ship_mode} standard of {std_sched} to {sched} day(s). "
                "The model was trained only on standard promises, so this risk comes from history: the "
                f"share of past {ship_mode} orders that took longer than {sched} day(s). "
                f"The model's estimate with the standard promise is {model_p:.0%}.")
    with right:
        st.subheader("Recommended preventive actions")
        for r in recommend(model, order, p, meta):
            icon = {"High": "🔴", "Medium": "🟠", "Low": "🟢"}[r["priority"]]
            st.markdown(f"{icon} **{r['action']}**  \n<small>{r['reason']}</small>",
                        unsafe_allow_html=True)

    with st.expander(f"Exact model input for this order ({len(FEATURES)} features)"):
        st.dataframe(model_order.T.astype(str).rename(columns={0: "Value"}), width="stretch")

    st.subheader("What-if: same order, different shipping mode")
    wi = what_if_shipping(model, order, meta)
    st.dataframe(
        wi.style.format({"Predicted late risk": "{:.0%}", "Historical late rate": "{:.0%}"})
          .background_gradient(subset=["Predicted late risk"], cmap="RdYlGn_r", vmin=0, vmax=1),
        width="stretch", hide_index=True)
    st.caption("Each mode is scored with its standard promise.")

# ---------------------------------------------------------------- batch
with tab_batch:
    st.write("Upload a CSV of upcoming orders. It can be raw DataCo-format rows, or rows "
             "with exactly the model's feature columns (download the template below).")
    st.download_button("Download sample template (25 orders)",
                       SAMPLE_PATH.read_bytes(), "sample_orders.csv", "text/csv")
    up = st.file_uploader("Orders CSV", type="csv")
    if up is not None:
        try:
            raw = pd.read_csv(up, encoding="latin-1")
            X = prepare_input(raw)
        except Exception as e:  # show a friendly message instead of a traceback
            st.error(f"Could not read the file: {e}")
            st.stop()
        out = raw.copy()
        out["late_risk"] = model.predict_proba(X)[:, 1]
        out["risk_band"] = out["late_risk"].apply(risk_band)
        # Vectorised what-if: best shipping mode per order.
        alt = {}
        for mode, info in modes.items():
            Xm = X.copy()
            Xm["Shipping Mode"], Xm["Days for shipment (scheduled)"] = mode, info["scheduled_days"]
            alt[mode] = model.predict_proba(Xm)[:, 1]
        alt = pd.DataFrame(alt)
        out["best_shipping_mode"] = alt.idxmin(axis=1)
        out["risk_if_switched"] = alt.min(axis=1)
        out = out.sort_values("late_risk", ascending=False)

        k1, k2, k3 = st.columns(3)
        k1.metric("Orders scored", f"{len(out):,}")
        k2.metric("High-risk orders", f"{(out.risk_band == 'High').sum():,}")
        k3.metric("Average risk", f"{out.late_risk.mean():.0%}")
        show = ["late_risk", "risk_band", "best_shipping_mode", "risk_if_switched"] + FEATURES
        st.dataframe(out[[c for c in show if c in out.columns]].style.format(
            {"late_risk": "{:.0%}", "risk_if_switched": "{:.0%}"}),
            width="stretch", hide_index=True)
        st.download_button("Download scored orders", out.to_csv(index=False).encode(),
                           "scored_orders.csv", "text/csv")

# ---------------------------------------------------------------- insights
with tab_insight:
    st.subheader("Model comparison (held-out test set)")
    mdf = pd.DataFrame(meta["metrics"]).T
    st.dataframe(mdf.style.format("{:.3f}", subset=["accuracy", "precision", "recall", "f1", "roc_auc"])
                 .highlight_max(subset=["roc_auc"], color="#d4edda"), width="stretch")
    st.caption(f"Split by order (no line of a test order is seen in training). 5-fold grouped "
               f"cross-validated ROC-AUC of {meta['best_model']}: "
               f"{meta['cv_roc_auc_mean']:.3f} ± {meta['cv_roc_auc_std']:.3f}. "
               "The 'Rule' rows use no machine learning.")

    a, b = st.columns(2)
    with a:
        fi = pd.Series(meta["feature_importance"]).head(12)[::-1]
        fig = go.Figure(go.Bar(x=fi.values, y=fi.index, orientation="h", marker_color="#3b6ea5"))
        fig.update_layout(title="What drives delay risk (feature importance)", height=420,
                          margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, width="stretch")
    with b:
        cm = meta["confusion_matrix"]
        fig = go.Figure(go.Heatmap(z=cm, x=["Pred: on time", "Pred: late"],
                                   y=["Actual: on time", "Actual: late"],
                                   text=cm, texttemplate="%{text:,}", colorscale="Blues",
                                   showscale=False))
        fig.update_layout(title="Confusion matrix", height=420, yaxis_autorange="reversed",
                          margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, width="stretch")

    st.subheader("Historical delivery performance")
    mt = pd.DataFrame(modes).T.reset_index(names="Shipping Mode")
    c, d = st.columns(2)
    with c:
        fig = go.Figure()
        fig.add_bar(x=mt["Shipping Mode"], y=mt["scheduled_days"], name="Promised days")
        fig.add_bar(x=mt["Shipping Mode"], y=mt["avg_actual_days"], name="Average actual days")
        fig.update_layout(title="Promised vs actual shipping days", barmode="group", height=380)
        st.plotly_chart(fig, width="stretch")
    with d:
        reg = pd.Series(meta["late_rate_by_region"]).sort_values()
        fig = go.Figure(go.Bar(x=reg.values, y=reg.index, orientation="h", marker_color="#c0392b"))
        fig.update_layout(title="Late rate by destination region", height=380,
                          xaxis_tickformat=".0%", margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, width="stretch")
        st.caption("Regional differences are small, and within a shipping mode region does not "
                   "predict the transit time (tested with an order-level split).")

# ---------------------------------------------------------------- about
with tab_about:
    st.markdown("""
**Problem.** Supply chain delivery delays increase operational costs, upset customers and
disrupt business operations. Traditional monitoring only spots delays after they happen.

**Solution.** A classification model predicts the probability that an order will be
delivered late *before shipment*, and a recommendation layer suggests preventive actions:
switching shipping mode, quoting a realistic lead time, respecting the Same Day noon
cut-off, and contacting the customer early.

**What the data shows.** Lateness is decided by the shipping mode's promise and, for Same Day,
by the noon order cut-off. Second and Standard Class orders take 2–6 days at random, so other
order details (region, category, price, quantity...) do not change the risk.

**Data.** *DataCo Smart Supply Chain for Big Data Analysis* (Constante, Silva & Pereira,
Mendeley Data, 2019, DOI 10.17632/8gx2fvg2k6.5, CC BY 4.0), about 180k orders.

**Preventing data leakage.** Columns only known after dispatch (actual shipping days, delivery
status, order status, shipping date) are excluded, and cancelled shipments are removed.
The model sees only what a planner knows when the order is placed. Train and test sets are
split by order, because all lines of one order share the same outcome.
""")
