# Unsupervised Learning — PR 1
## Mall Customer Segmentation Using Clustering Algorithms

## 1. Project Overview

Customer segmentation is an important part of retail business analytics. It helps a business understand different types of customers and create suitable marketing strategies for each group.

In this project, the Mall Customer Segmentation dataset is analysed using **unsupervised machine learning**. Three clustering algorithms — **K-Means, Agglomerative Hierarchical Clustering and DBSCAN** — are applied to group customers based on their annual income and spending score.

The main objective is to explore customer behaviour, discover groups with similar characteristics, compare the clustering algorithms and identify useful business insights for mall management.

## 2. Dataset Information

This project uses the **Mall Customer Segmentation Dataset**, available on Kaggle.

- **Dataset name:** Mall Customer Segmentation Data
- **Source:** Kaggle
- **Dataset link:** https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python
- **CSV file:** `Mall_Customers.csv`
- **Number of records:** 200
- **Number of original columns:** 5
- **Domain:** Retail / Customer Analytics
- **License:** CC0 — Public Domain

### Dataset Features

| Column | Description |
|---|---|
| CustomerID | Unique customer identification number |
| Gender | Customer gender |
| Age | Customer age in years |
| Annual Income (k$) | Estimated annual income in thousands of dollars |
| Spending Score (1-100) | Mall-assigned score based on customer spending behaviour |

`CustomerID` is removed before modelling because it is an identifier and does not describe customer behaviour. The remaining columns are prepared for analysis.

**Important:** Download `Mall_Customers.csv` from the Kaggle page and keep it in the same folder as the Jupyter Notebook.

## 3. Data Preprocessing

Before applying clustering algorithms, the dataset is prepared through the following steps:

1. **Load the data:** Read the CSV file using Pandas.
2. **Inspect the data:** Check the first records, data types, descriptive statistics, missing values and duplicate rows.
3. **Rename columns:** Rename `Annual Income (k$)` to `Annual_Income` and `Spending Score (1-100)` to `Spending_Score` for easier coding.
4. **Remove the identifier:** Drop the `CustomerID` column because it is not useful for measuring customer similarity.
5. **Encode Gender:** Convert the text values into numerical labels.
6. **Scale numeric features:** Apply `StandardScaler` to `Age`, `Annual_Income` and `Spending_Score`.
7. **Select features:** Use `Annual_Income` and `Spending_Score` as the primary two features for clustering and visualisation.

### Why is Feature Scaling Important?

Clustering algorithms such as K-Means and DBSCAN use distance calculations. If features have very different numerical ranges, a feature with larger values may have more influence on the distance. StandardScaler brings the numeric features to a comparable scale, helping prevent this problem.

## 4. Exploratory Data Analysis (EDA)

Exploratory Data Analysis is performed to understand the dataset before clustering.

The notebook includes:

- **Histograms with KDE:** Used to understand the distributions of age, annual income and spending score.
- **Pairplot:** Used to view relationships between feature pairs and identify possible groupings.
- **Correlation heatmap:** Displays the correlation between numerical features and helps identify the strength and direction of linear relationships.

The combination of annual income and spending score is useful for customer segmentation because it allows customers to be compared by both their earning level and spending behaviour.

## 5. Clustering Algorithms

### 5.1 K-Means Clustering

K-Means is an unsupervised learning algorithm that divides data into a specified number of clusters. It assigns each observation to the nearest cluster centroid and updates the centroids until the clustering stabilises.

The following steps are included:

- Apply the Elbow Method for values of k from 1 to 10.
- Calculate inertia for each value of k.
- Calculate Silhouette Scores for k values from 2 to 10.
- Select a cluster count based on the plots and analysis.
- Fit the final K-Means model.
- Visualise the clusters and their centroids.
- Create a cluster profile table using average age, annual income and spending score.

**Elbow Method:** Helps estimate a suitable number of clusters by identifying the point where the reduction in inertia begins to slow down.

**Silhouette Score:** Measures how well observations fit within their own clusters compared with other clusters. A higher score generally indicates better-defined clusters.

### 5.2 Agglomerative Hierarchical Clustering

Agglomerative Hierarchical Clustering is a bottom-up clustering method. It begins with each observation as an individual cluster and repeatedly merges the closest clusters.

The notebook uses **Ward linkage**, which selects merges that minimise the increase in within-cluster variance.

The following steps are included:

- Calculate the Ward linkage matrix.
- Plot a dendrogram to understand the hierarchical structure.
- Use the dendrogram to help select a cluster count.
- Fit the Agglomerative Clustering model.
- Visualise the resulting customer groups.
- Compare the cluster profiles and visual results with K-Means.

A dendrogram is useful because it shows how observations and groups are merged at different distances.

### 5.3 DBSCAN Clustering

DBSCAN stands for **Density-Based Spatial Clustering of Applications with Noise**. It identifies clusters by finding areas with a high concentration of data points.

Unlike K-Means, DBSCAN does not require the number of clusters to be specified in advance. It can also identify observations that do not belong to dense groups and label them as noise (`-1`).

Two important parameters are:

- **eps:** The maximum distance between points for them to be considered neighbours.
- **min_samples:** The minimum number of nearby points required to form a dense region.

The notebook includes:

- A 4-nearest-neighbour distance plot to help estimate `eps`.
- A parameter search using different `eps` and `min_samples` values.
- A results table containing cluster count, noise-point count and Silhouette Score.
- A final DBSCAN model and scatter plot showing clusters and noise points.

## 6. Comparison of Clustering Algorithms

The three algorithms are compared using scatter plots and evaluation metrics.

| Algorithm | Main Approach | Key Characteristic |
|---|---|---|
| K-Means | Centroid-based | Requires the number of clusters in advance |
| Agglomerative Hierarchical | Hierarchy-based | Builds a hierarchy of merged clusters |
| DBSCAN | Density-based | Can identify noise and irregularly shaped clusters |

### Evaluation Metrics

The notebook calculates the following metrics:

1. **Silhouette Score:** A higher score generally indicates better cluster cohesion and separation.
2. **Davies-Bouldin Index:** A lower score generally indicates better separation between clusters.
3. **Calinski-Harabasz Index:** A higher score generally indicates better-defined clusters.

For DBSCAN, noise points are excluded from the metric calculations. The metrics are interpreted together with the scatter plots and number of clusters because one metric alone does not determine the best algorithm.

## 7. Business Insights and Customer Segments

Customer segmentation can help mall management understand different customer groups and plan targeted marketing campaigns.

The K-Means cluster profile is used to examine customer groups. Depending on the actual mean annual income and spending score, segments can be described as:

- **High Income, High Spenders:** Customers with higher income and higher spending scores. Premium memberships, exclusive offers and loyalty rewards may be suitable.
- **High Income, Low Spenders:** Customers with higher income but lower spending scores. Personalised recommendations and premium product promotions may encourage engagement.
- **Low Income, High Spenders:** Customers with lower income but higher spending scores. Value bundles and reward points may support repeat visits.
- **Low Income, Low Spenders:** Customers with lower income and lower spending scores. Affordable deals and seasonal discounts may be suitable.

These are general segment descriptions. The actual cluster profiles and results should be checked after running the notebook.

### Recommended Algorithm

K-Means is a practical starting choice when mall management needs customer groups that are relatively easy to explain and use for marketing. Hierarchical clustering is helpful when the hierarchy of groups is important, while DBSCAN is useful when identifying dense regions and noise points is a priority.

## 8. Technologies and Libraries Used

The project is developed using Python and Jupyter Notebook.

| Technology / Library | Purpose |
|---|---|
| Python | Main programming language |
| Jupyter Notebook | Writing and running the project |
| Pandas | Data loading and manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualisation |
| Seaborn | Statistical plots and visualisation |
| Scikit-learn | Scaling, clustering and evaluation metrics |
| SciPy | Hierarchical clustering and dendrogram |

## 9. How to Run the Project

Follow these steps to run the notebook on your computer:

**Step 1:** Download or clone this GitHub repository.

**Step 2:** Download `Mall_Customers.csv` from the Kaggle dataset link provided above.

**Step 3:** Place the CSV file in the same directory as `UL_PR1.ipynb`.

**Step 4:** Install the required Python libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy jupyter
```

**Step 5:** Start Jupyter Notebook:

```bash
jupyter notebook
```

**Step 6:** Open `UL_PR1.ipynb`.

**Step 7:** Select **Kernel → Restart & Run All** to execute all notebook cells in order.

Review the output plots, tables and explanations after execution. The actual cluster assignments and evaluation scores are generated from the dataset when the notebook runs.

## 10. Project Structure

```text
Unsupervised-Learning-PR1/
│
├── UL_PR1.ipynb
├── UL_PR1.html
├── Mall_Customers.csv
├── README.md
├── requirements.txt
│
└── screenshots/
    ├── elbow_method.png
    ├── dendrogram.png
    ├── dbscan_k_distance.png
    └── clustering_comparison.png
```

The HTML file is an exported version of the notebook. The screenshots folder can contain important plots from the project for easier viewing on GitHub.

## 11. Conclusion

This project demonstrates the use of three unsupervised learning algorithms — K-Means, Agglomerative Hierarchical Clustering and DBSCAN — for mall customer segmentation.

Through data preprocessing, exploratory analysis, feature scaling, clustering and model comparison, the project explores how customers can be grouped according to their annual income and spending behaviour.

The resulting customer segments can provide useful information for marketing decisions, customer engagement and promotional planning. The project also demonstrates the differences between centroid-based, hierarchical and density-based clustering approaches.

---

**Project:** Unsupervised Learning — Practical Report 1  
**Institute:** Red & White Skill Education  
**Dataset:** Mall Customer Segmentation Dataset (Kaggle)
