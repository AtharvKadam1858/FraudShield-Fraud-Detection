# 🛡️ FraudShield — Fraud Detection Project
### Codec Technologies Internship

---

## ▶️ HOW TO RUN (Only 2 steps)

### Step 1 — Install (open CMD, paste this, press Enter)
```
pip install numpy pandas matplotlib seaborn openpyxl
```

### Step 2 — Run (paste this, press Enter)
```
python fraud_detection.py
```

Wait ~2 minutes. Everything is done automatically.

---

## 📂 Output Files (created in outputs/ folder)

| File | What it shows |
|------|--------------|
| Chart1_Overview_Dashboard.png | Main fraud overview |
| Chart2_Alert_Dashboard.png | 🚨 Alert-based dashboard |
| Chart3_Fraud_Patterns.png | Fraud pattern analysis |
| Chart4_Model_Performance.png | ML model metrics & ROC |
| Chart5_SMOTE_Balance.png | Class imbalance before/after |
| FraudShield_PowerBI_Data.xlsx | Load this in Power BI |

---

## ✅ Requirements Covered

- ✅ Anonymized transaction dataset (2000 transactions)
- ✅ Isolation Forest anomaly detection (built from scratch)
- ✅ AutoEncoder anomaly detection (built from scratch)
- ✅ SMOTE class imbalance handling
- ✅ Alert-based dashboard (Chart 2 + Power BI Excel)

---

## 📊 Power BI

1. Open Power BI Desktop
2. Click Get Data → Excel
3. Select: `outputs/FraudShield_PowerBI_Data.xlsx`
4. Load all 5 sheets
5. Build visuals using the data
