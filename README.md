# Constraint-Based Clustering System (Mall Customers)

A production-grade machine learning system for customer segmentation using **COP-KMeans** (Constraint-Oriented Partitional K-Means). This implementation enhances traditional K-Means by incorporating domain knowledge via **Must-Link (ML)** and **Cannot-Link (CL)** constraints.

## 🚀 Key Features
- **Custom COP-KMeans Implementation**: From-scratch implementation with k-means++ initialization and a robust **soft-fallback strategy** for infeasible constraint sets.
- **Logic-Based Constraints**: Automatically generates constraints based on domain logic (e.g., consumers with similar spending/income patterns are "Must-Linked").
- **Full Evaluation Suite**: Compare constrained clustering vs. baseline K-Means using Silhouette Score, Calinski-Harabasz, Davies-Bouldin, and Constraint Satisfaction Rate (CSR).
- **Rich Visualizations**: PCA-reduced scatter plots, constraint overlays, radar cluster profiles, and performance comparison charts.
- **Modular Architecture**: Professional src-centric directory structure for scalability.

## 📂 Project Structure
```
├── data/
│   └── raw/               # Mall_Customers.csv
├── src/
│   ├── data/              # load_data.py
│   ├── constraints/       # constraint_generator.py
│   ├── models/            # constrained_kmeans.py
│   ├── evaluation/        # metrics.py
│   └── visualization/     # plot_clusters.py
├── notebooks/
│   └── 01_exploration.ipynb # Interactive walkthrough
├── outputs/               # Saved plots and figures
├── main.py                # Command-line entry point
└── requirements.txt
```

## 🛠️ Setup & Usage

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Pipeline
```bash
python main.py --k 5 --n-constraints 60
```

### 3. Parameters
- `--k`: Number of clusters (default: 5)
- `--constraint`: `logic`, `random`, or `combined`
- `--n-constraints`: Number of ML/CL pairs to generate
- `--genre`: Include Gender in features
- `--log-level`: `DEBUG`, `INFO`, etc.

## 📊 Sample Output
The system generates a full report in the console and saves 7+ visualization PNGs to the `outputs/` folder, including:
- `before_after.png`: Direct comparison of baseline vs. constrained results.
- `constraint_overlay.png`: Visual proof of constraint satisfaction.
- `radar_profiles.png`: Behavioral profile for each customer segment.
