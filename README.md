# CardioCare Analytics: End-to-End Disease Risk Pipeline

### 70,000 Patient Records. 12 Clinical Features. One Predictive Engine.

This repository hosts the full data engineering and machine learning pipeline for **CardioCare Analytics**. We aren't just analyzing historical data; we are building a deployment-ready system to flag high-risk cardiovascular patients and segment them into treatable phenotypes.

---

## 🛠 The Engineering: "The Grunt Work" (Data Preprocessing)

Real-world medical data is messy. Before any model could touch this dataset, we had to build a cleaning pipeline to handle human error and physiological impossibilities.

**The Raw Data:** 70,000 rows representing patient vitals (Age, Gender, Height, Weight, AP Hi/Lo, Cholesterol, Glucose, etc.).

### What We Actually Did
Most tutorials skip this, but this is where the model is made or broken.

1.  **Sanity Checks & Outlier Decapitation:**
    * We found blood pressure readings that were medically impossible (e.g., systolic > 250 or negative numbers).
    * **Action:** Implemented hard caps based on clinical thresholds (`ap_hi` > 250 and `ap_lo` > 200 were dropped or capped) to prevent these outliers from skewing the weights of our neural networks.
2.  **Feature Engineering:**
    * Raw age was in days (useless for interpretation). We converted this to **Years** to align with standard medical actuarial tables.
    * Calculated **BMI** (Body Mass Index) from height and weight to create a composite risk feature.
3.  **Scaling Strategy:**
    * We didn't use Standard Scaler. Medical data has heavy tails.
    * **Action:** Applied `RobustScaler` to Age, Height, and Weight. This scales features using statistics that are robust to outliers, ensuring that one 200kg patient doesn't crash the scaling for the average population.
4.  **Imbalance Handling:**
    * The dataset was balanced using **SMOTE** (Synthetic Minority Over-sampling Technique) to ensure our model doesn't just guess "Healthy" 90% of the time.

![Correlation Heatmap](path/to/your/correlation_heatmap.png)
*(Above: Correlation heatmap showing relationships between cardiovascular features)*

---

## 🔍 Exploratory Analysis: The Patterns

We dug into the 70k records to find the "smoking guns" of heart disease.

* **The Age Factor:** Clear linear progression of risk as age increases, specifically spiking in the 55-60 bracket.
* **The Pressure Cooker:** High diastolic pressure (`ap_lo`) proved to be a stronger silent killer than expected compared to systolic spikes.
* **Cholesterol & Glucose:** While dangerous, they are less predictive in isolation than when combined with physical inactivity.

![Blood Pressure Distribution](path/to/your/bp_distribution_plot.png)

---

## 🤖 Supervised Learning: The Triage Engine

**Goal:** >85% Accuracy for early intervention.

We moved beyond simple decision trees. We implemented an ensemble approach to minimize false negatives (telling a sick patient they are healthy is the worst-case scenario).

* **XGBoost:** Tuned with `n_estimators=500` and `max_depth=8`. This is our heavy lifter, capturing the sharp decision boundaries between "Stage 1 Hypertension" and "Critical Risk."
* **Random Forest:** Used primarily for **Feature Importance extraction**, helping us tell doctors *why* a patient was flagged (e.g., "It's not just the weight, it's the weight *plus* the high glucose").
* **Evaluation:** Validated using Stratified 5-Fold Cross-Validation to ensure the model holds up across different patient demographics.

---

## 🧬 Unsupervised ML: Patient Phenotyping

Predicting *who* is sick is step one. Knowing *how* they are sick is step two. We used clustering to group patients into phenotypes for personalized treatment plans.

1.  **K-Means (k=6):** We segmented the population into 6 distinct clusters.
    * *Example Cluster:* "Young, smoker, high stress (high AP), low BMI."
    * *Example Cluster:* "Older, non-smoker, high cholesterol, high BMI."
2.  **DBSCAN:** Used to identify **Anomalies**. These are patients who don't fit standard profiles (e.g., young, fit, but extremely high risk) who require specialized genetic testing.
3.  **t-SNE Visualization:** We reduced the 12-dimensional clinical space into 2D to visualize how these clusters separate medically.

![t-SNE Cluster Plot](path/to/your/tsne_plot.png)

---

## 🧠 Deep Learning: The "Wide & Deep" Architecture

To squeeze out the final percentage points of performance and capture non-linear relationships that Tree models miss, we architected a Deep Neural Network.

* **Architecture:** A 5-layer DNN (256 -> 128 -> 64 -> 32 -> 16).
* **Regularization:** Heavy use of **Dropout (0.3)** and **Batch Normalization**. This prevents the "memory" of the network from memorizing specific patients, forcing it to learn general physiological rules.
* **Autoencoders:** We utilized an autoencoder (12->8->4->8->12) for unsupervised feature extraction, compressing patient data into a "latent space" before feeding it into the classifier.

![Neural Network Architecture](path/to/your/dnn_diagram.png)

---

## 🚀 How to Run

1.  **Environment Setup:**
    ```bash
    pip install -r requirements.txt
    ```
2.  **Run the Pipeline:**
    Execute the Jupyter Notebook `Heart Disease Risk Prediction & Patient Clustering.ipynb`. This will trigger the cleaning -> training -> visualization flow.

---
