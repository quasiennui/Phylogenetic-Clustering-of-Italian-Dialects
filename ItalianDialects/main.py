import pandas as pd
import numpy as np
from Levenshtein import distance as lev_distance
from scipy.cluster.hierarchy import linkage, dendrogram
import matplotlib.pyplot as plt
import seaborn as sns

# --- 1. Load your existing CSV ---
csv_file = "lexical_data_100_real.csv"  # your 100-word CSV
data = pd.read_csv(csv_file)
print("CSV loaded successfully!")
print(data.head())

# --- 2. Compute pairwise lexical distances ---
dialects = data.columns[1:]  # all columns except 'Word'
n = len(dialects)
dist_matrix = np.zeros((n, n))

for i in range(n):
    for j in range(n):
        total_dist = 0
        for word_idx in range(len(data)):
            w1 = str(data.iloc[word_idx, i+1])
            w2 = str(data.iloc[word_idx, j+1])
            total_dist += lev_distance(w1, w2)
        dist_matrix[i, j] = total_dist / len(data)

dist_df = pd.DataFrame(dist_matrix, index=dialects, columns=dialects)
print("\nLexical distance matrix:")
print(dist_df)

# --- 3. Hierarchical clustering ---
linked = linkage(dist_matrix, method='average')

# Create both figures before showing
plt.figure(1, figsize=(10, 6))
dendrogram(linked, labels=dialects, orientation='top', distance_sort='descending')
plt.title("Dialect Clustering Dendrogram")

plt.figure(2, figsize=(8, 6))
sns.heatmap(dist_df, annot=True, cmap="YlGnBu")
plt.title("Dialect Pairwise Distances Heatmap")

# Show both at the same time
plt.show()