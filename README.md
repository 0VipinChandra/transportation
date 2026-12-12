# 🚚 Supply Chain Delivery Delay Risk Prediction

Predict whether an order will be **delivered late before it ships**, and recommend
**preventive management actions**, with a machine learning model served through a Streamlit web app.

## Problem statement
Supply chain delivery delays raise operational costs, upset customers and disrupt business
operations. Traditional monitoring only spots delays *after* they occur. This project predicts
delivery risk at order-placement time, so planners can act before the shipment leaves.

## Dataset
**DataCo Smart Supply Chain for Big Data Analysis**: Constante, Silva & Pereira (2019),
Mendeley Data V5, DOI [10.17632/8gx2fvg2k6.5](https://data.mendeley.com/datasets/8gx2fvg2k6/5), CC BY 4.0.
It has 180,519 order lines and 53 columns. The target is `Late_delivery_risk` (1 = late, 0 = on time).
See [`data/README.md`](data/README.md) for download instructions (the raw file is not committed).

## Approach
1. **Leakage control:** the model only uses information known when the order is placed.
2. **Cleaning:** the 7,754 *cancelled* shipments are removed, because the dataset labels them "not late"
   by construction. That leaves 172,765 order lines from 62,897 orders (57.3% late).
3. **Split by order:** one order has about 2.75 order lines that always share the same label, so the
   80/20 train/test split and the 5-fold cross-validation keep every order on one side
   (`GroupShuffleSplit` / `StratifiedGroupKFold` on `Order Id`). A random row split puts lines of 84% of
   test orders into training and inflates ROC-AUC from about 0.77 to 0.82.
4. **Models:** two rule baselines, Logistic Regression, Random Forest and XGBoost. Each ML model uses
   one-hot encoding plus scaling in a scikit-learn `Pipeline`.
5. **Recommendation layer** ([`src/recommend.py`](src/recommend.py)):
   - a **what-if simulation**: the same order is re-scored under every shipping mode;
   - **realistic lead-time quotes** based on historical 90th-percentile transit times;
   - the **Same Day noon cut-off**: orders placed at 12:00 or later arrive the next day;
   - **customer communication and watch-list actions**, depending on the risk band.

### Columns kept and dropped (53 raw columns)

| Group | Columns | Count |
|---|---|---|
| **Kept: model features** | Shipping Mode, Days for shipment (scheduled), Type (payment), Customer Segment, Market, Order Region, Department Name, Category Name, Order Item Quantity, Order Item Product Price, Order Item Discount Rate, Sales, Order Item Profit Ratio | 13 |
| **Kept: derived from the order date** | order_month, order_weekday, order_hour (from `order date (DateOrders)`) | 3 features from 1 column |
| **Target** | Late_delivery_risk | 1 |
| Dropped: leakage (known only after shipment) | Days for shipping (real), Delivery Status, Order Status, shipping date (DateOrders) | 4 |
| Dropped: personal data and IDs | Customer Email / Password / Fname / Lname / Street / Zipcode, Order Zipcode, Customer Id, Order Customer Id, Order Id\*, Order Item Id, Order Item Cardprod Id, Product Card Id, Category Id, Department Id, Product Category Id, Product Image, Product Description, Product Status, Latitude, Longitude | 21 |
| Dropped: duplicates of kept columns | Product Price, Order Item Discount, Order Item Total, Sales per customer, Order Profit Per Order, Benefit per order | 6 |
| Dropped: too detailed, no added value | Product Name, Order City, Order State, Order Country, Customer City, Customer State, Customer Country | 7 |

\*`Order Id` is not a model input; it is used only to split the data by order.

## Results (test set: 34,272 order lines from orders never seen in training)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Rule: shipping mode only | 0.692 | 0.882 | 0.537 | 0.667 | 0.738 |
| Rule: mode + Same Day noon cut-off | 0.719 | 0.890 | 0.583 | 0.705 | 0.772 |
| Logistic Regression | 0.706 | 0.886 | 0.561 | 0.687 | 0.746 |
| Random Forest | 0.719 | 0.890 | 0.583 | 0.705 | 0.771 |
| **XGBoost (selected)** | **0.718** | 0.889 | **0.583** | **0.704** | **0.771** |

XGBoost (200 trees, depth 3) has a grouped 5-fold cross-validated ROC-AUC of **0.774 ± 0.006** and a
training ROC-AUC of 0.801, so it barely overfits.

**Key findings**
- **The outcome is decided by the shipping mode and the Same Day cut-off.** Shipping mode accounts for
  89% of the model's importance:

  | Shipping mode | Promised days | Actual days | Late rate |
  |---|---|---|---|
  | First Class | 1 | always 2 | **100%** |
  | Second Class | 2 | 2–6, about 20% each | 80% |
  | Same Day | 0 | 0 before noon, 1 from noon | 48% |
  | Standard Class | 4 | 2–6, about 20% each | 40% |

- **Nothing else known at order time changes the transit time.** Within Standard Class, the average
  actual days of every region, category, market, segment, payment type, month, hour and quantity group
  lies between 3.7 and 4.1 days, and the differences between cities and states are no larger than chance
  alone produces (see report section 5.7). Inside Second and Standard Class the model's
  ROC-AUC is about 0.5, so about 72% accuracy is the ceiling for this dataset, and a simple rule reaches it.
- So the most effective preventive actions are to **quote a realistic lead time**, **switch the
  shipping mode**, and **take Same Day orders only before noon**, rather than "ship faster".

## Exported model

The notebook (Step 20) and `python -m src.train` write three files to [`models/`](models/):

| File | Contents |
|---|---|
| `delay_model.pkl` | The full scikit-learn `Pipeline` (one-hot encoding + scaling + XGBoost), saved with Python's `pickle` |
| `metadata.json` | Test metrics, feature list, dropdown options and historical statistics used by the apps |
| `sample_orders.csv` | 25 test orders in the model's input format, a template for batch scoring |

Load it and score an order from Python (use the library versions in `requirements.txt`; a pickle
should only be loaded from a source you trust):

```python
import json, pickle
import pandas as pd

with open("models/delay_model.pkl", "rb") as f:
    model = pickle.load(f)
features = json.load(open("models/metadata.json"))["features"]

order = pd.DataFrame([{
    "Shipping Mode": "First Class", "Type": "DEBIT", "Customer Segment": "Consumer",
    "Market": "USCA", "Order Region": "West of USA", "Department Name": "Apparel",
    "Category Name": "Cleats", "Days for shipment (scheduled)": 1,
    "Order Item Quantity": 1, "Order Item Product Price": 59.99,
    "Order Item Discount Rate": 0.10, "Sales": 59.99, "Order Item Profit Ratio": 0.25,
    "order_month": 12, "order_weekday": 2, "order_hour": 15,
}])[features]

print(model.predict_proba(order)[:, 1])   # probability of late delivery, about 1.0 for First Class
```

## Project structure
```
├── Supply_Chain_Delay_Prediction.ipynb  # step-by-step notebook: data → EDA → models → export
├── app1.py                 # self-contained Streamlit "playground" (loads models/ only)
├── app.py                  # Streamlit web app (uses src/ modules)
├── run.bat                 # Windows launcher for app1.py
├── requirements.txt        # pinned library versions
├── src/
│   ├── config.py           # paths, features, leakage list, risk bands
│   ├── data_prep.py        # loading, cleaning, date features
│   ├── train.py            # training, comparison, export
│   └── recommend.py        # what-if + preventive action rules
├── models/
│   ├── delay_model.pkl     # trained pipeline (preprocessing + XGBoost)
│   ├── metadata.json       # metrics, options, historical stats used by the apps
│   └── sample_orders.csv   # template for batch scoring
├── reports/                # project report, presentation, speaker script, figures/
└── data/raw/               # DataCo CSV goes here (git-ignored)
```

## Run locally
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
streamlit run app1.py             # playground UI (run.bat does the same on Windows)
streamlit run app.py              # alternative app using the src/ modules

# step-by-step walkthrough (needs the raw CSV)
jupyter notebook Supply_Chain_Delay_Prediction.ipynb

# optional: retrain from the command line (needs data/raw/DataCoSupplyChainDataset.csv, about 5 min)
python -m src.train
```

## The web app
- **Predict an order:** enter order details to get a risk gauge, a risk band (Low / Medium / High),
  ranked preventive actions and a what-if table across shipping modes. In `app.py` **all 16 model
  features** can be set (market, department and sales start from values derived from region,
  category and price × quantity, but can be changed), a table lists every feature with its meaning and
  importance, and an expander shows the exact model input. In `app1.py` a wide sidebar shows
  **all 16 inputs** on one screen in two columns, most important first (shipping mode 89.0%,
  promised days 3.7%, order hour 2.2%, region 1.8%, category 1.6%, ...), each labelled with its importance.
- **Test a new delivery promise:** promised days defaults to the mode's standard (First Class 1,
  Second 2, Standard 4, Same Day 0) and can be changed. The model only ever saw the standard promise
  for each mode, so for any other value the app estimates the risk from history: the share of past
  orders in that mode that took longer than the new promise.
- **Batch scoring:** upload a CSV (raw DataCo format or the template) and download the risks and
  best shipping mode for each order.
- **Model insights:** model comparison, feature importance, confusion matrix, and promised vs actual days.

## Limitations
- The dataset covers 2015–2018 and is from one company, so the model would need retraining on current data.
- "Late" means the order arrived later than the *promised* days, so the label reflects SLA design as much as logistics.
- Second and Standard Class transit times look randomly generated, so this public dataset appears partly
  synthetic. Carrier, distance, weather, stock and warehouse-load data would be needed to predict
  individual orders in those modes.
- `delay_model.pkl` must be loaded with the same scikit-learn and XGBoost versions that created it.
