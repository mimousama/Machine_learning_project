# Age and Income Clustering Using K-Means

## 1. Project Description

This project uses the **K-Means clustering algorithm** to group individuals based on two characteristics:

- Age
- Income

The objective is to identify groups of individuals with similar age and income profiles using unsupervised machine learning.

## 2. Dataset

The dataset is named `AgeIncome.csv`.

It contains 30 observations and two numerical variables:

| Variable | Description |
|---|---|
| Age | Age of each individual |
| Income | Income of each individual |

## 3. Technologies and Libraries

The project uses Python and the following libraries:

- **Pandas:** Data loading and manipulation.
- **NumPy:** Numerical operations.
- **Matplotlib:** Data visualization.
- **Seaborn:** Statistical visualization.
- **Scikit-learn:** K-Means clustering, StandardScaler and silhouette score.

## 4. Project Steps

### Step 1: Data Exploration
- Load the dataset.
- Display the first rows.
- Check data types.
- Identify missing values and duplicates.
- Calculate descriptive statistics.

### Step 2: Data Cleaning
- Convert Age and Income into numerical values.
- Replace missing values with the median.
- Remove duplicate observations.

### Step 3: Data Visualization
Create visualizations to understand the dataset:
- Age distribution.
- Income distribution.
- Relationship between Age and Income.

### Step 4: Data Standardization
Use `StandardScaler` to standardize Age and Income.

This step ensures that both variables contribute fairly to the clustering process.

### Step 5: K-Means Clustering with K=3
Apply K-Means with three clusters.

Analyze:
- Number of individuals in each cluster.
- Average age and income per cluster.
- Cluster distribution using a scatter plot.

### Step 6: Finding the Best Number of Clusters
Test different values of K, from 2 to 9.

Use two evaluation methods:
- **Elbow Method:** Evaluates the inertia to identify a suitable number of clusters.
- **Silhouette Score:** Measures how well-separated the clusters are.

The best K is selected based on the highest silhouette score.

### Step 7: Final Clustering
The best number of clusters identified by the silhouette score is:

**K = 6**

The final model assigns each individual to one of six clusters.

## 5. Results

### K-Means with K=3

| Cluster | Average Age | Average Income | Individuals |
|---|---:|---:|---:|
| 0 | 57.88 | 47,729.13 | 8 |
| 1 | 32.58 | 20,363.58 | 12 |
| 2 | 52.50 | 21,416.10 | 10 |

### K-Means with Best K=6

| Cluster | Average Age | Average Income | Individuals |
|---|---:|---:|---:|
| 0 | 57.40 | 25,399.40 | 5 |
| 1 | 62.50 | 55,866.50 | 4 |
| 2 | 23.50 | 14,357.75 | 4 |
| 3 | 37.13 | 23,366.50 | 8 |
| 4 | 53.25 | 39,591.75 | 4 |
| 5 | 47.60 | 17,432.80 | 5 |

**Best Silhouette Score:** 0.5228

The score indicates a reasonably good separation between the clusters, although the grouping is not perfect.

## 6. Output File

The final results are saved in:

`AgeIncome_Cluster_Results.csv`

This CSV file contains:
- Original Age values.
- Original Income values.
- `Cluster_K3`: Cluster assignments using K=3.
- `Cluster_BestK`: Cluster assignments using K=6.

The file can be opened using Excel or imported into another Python project for further analysis.

## 7. How to Run the Project

1. Install Python.
2. Install the required libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

3. Place `AgeIncome.csv` in the project directory.
4. Run the Python script:

```bash
python clustering.py
```

5. Check the generated file:

`AgeIncome_Cluster_Results.csv`

## 8. Conclusion

This project demonstrates how K-Means clustering can identify groups of individuals based on age and income.

The analysis tested different numbers of clusters and selected K=6 based on the highest silhouette score (0.5228).

Since the dataset contains only 30 observations, the results should be interpreted as exploratory rather than definitive.

The project provides a practical example of unsupervised machine learning and customer segmentation.
