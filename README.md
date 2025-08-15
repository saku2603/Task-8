# Task 8: K-Means Clustering on Mall Customers Dataset

## 📌 Project Overview
This project applies **K-Means Clustering** to the `Mall_Customers.csv` dataset to segment customers based on purchasing patterns.  
We also use **Principal Component Analysis (PCA)** for visualization and evaluate the clustering quality using **Inertia** and **Silhouette Score**.

---

## 📊 Dataset
**File:** `Mall_Customers.csv`  
**Columns:**
- `CustomerID` – Unique customer identifier
- `Gender` – Male / Female
- `Age` – Customer’s age
- `Annual Income (k$)` – Annual income in $1000s
- `Spending Score (1-100)` – Spending score assigned by the mall

---

## 🛠 Steps Performed
1. **Load Dataset** → Using Pandas.
2. **Select Numerical Features** → Exclude categorical columns.
3. **Data Standardization** → Using `StandardScaler` for equal weightage.
4. **Dimensionality Reduction (PCA)** → Reduce to 2D for visualization.
5. **Elbow Method** → Determine optimal `K`.
6. **K-Means Clustering** → Fit model and predict clusters.
7. **Evaluation Metrics**:
   - **Inertia** – Measures how tightly clusters are packed.
   - **Silhouette Score** – Measures separation between clusters.
8. **Visualization** → Plot PCA-based cluster distribution.

---

## 📈 Results
- **Optimal K (from Elbow)**: *5* (example value, check your elbow plot)
- **Inertia**: *<value from your run>*
- **Silhouette Score**: *<value from your run>*

---

## 📷 Output Files
- `elbow_method.png` → Elbow curve showing optimal `K`
- `clusters.png` → Cluster visualization using PCA

---

## 💻 How to Run
1. Install dependencies:
   ```bash
   pip install pandas matplotlib scikit-learn
