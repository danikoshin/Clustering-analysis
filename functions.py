import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering
from sklearn.cluster import KMeans
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score, adjusted_rand_score
from collections import OrderedDict, Counter, defaultdict
from sklearn.preprocessing import StandardScaler

def load_data(path='Econom_Cities_data_upd_v3.csv'):
    df = pd.read_csv('Econom_Cities_data_upd_v3.csv')
    df['Cluster_hierarchical'] = df['Cluster_hierarchical'].apply(lambda x: x+1)
    df['Cluster_dbscan'] = df['Cluster_dbscan'].apply(lambda x: x+1 if x != -1 else x)
    df[['Cluster_hierarchical', 'Cluster_kmeans', 'Cluster_dbscan']] = df[['Cluster_hierarchical', 'Cluster_kmeans', 'Cluster_dbscan']].astype('str')

    return df

def standartization(df):
    scaler = StandardScaler()
    X = df[['Work', 'Price', 'Salary']]
    scaler.fit(X)
    X = scaler.transform(X)    
    return X

def hierarchical(X, n_clusters=6):
    model = AgglomerativeClustering(n_clusters=n_clusters, metric='euclidean', linkage='ward')
    model.fit(X)
    labels = model.labels_ + 1
    min_size = min(Counter(labels).values())
    max_size = max(Counter(labels).values())
    clusters = len(set(labels))
    silhouette = np.round(silhouette_score(X, labels), 2)
    calinski_harabasz = np.round(calinski_harabasz_score(X, labels), 2)
    davies_bouldin = np.round(davies_bouldin_score(X, labels), 2)
    results = {'algorithm': 'hierarchical', 'clusters': clusters,
               'min_size': min_size, 'max_size': max_size,
               'silhouette': silhouette, 'calinski_harabasz': calinski_harabasz, 
               'davies_bouldin': davies_bouldin, 'noise': 0}
    
    return results, labels

def kmeans(X, n_clusters=7):
    model = KMeans(n_clusters=n_clusters, init='k-means++', n_init=20, max_iter=1000, random_state=42)
    model.fit(X)
    labels = model.labels_+1
    min_size = min(Counter(labels).values())
    max_size = max(Counter(labels).values())
    clusters = len(set(labels))
    silhouette = np.round(silhouette_score(X, labels), 2)
    calinski_harabasz = np.round(calinski_harabasz_score(X, labels), 2)
    davies_bouldin = np.round(davies_bouldin_score(X, labels), 2)
    results = {'algorithm':'kmeans', 'clusters': clusters,
               'min_size': min_size, 'max_size': max_size,
               'silhouette': silhouette, 'calinski_harabasz': calinski_harabasz, 
               'davies_bouldin': davies_bouldin, 'noise': 0}

    return results, labels

def dbscan(X, eps=0.75, min_samples=5):
    db_model = DBSCAN(eps=eps, min_samples=min_samples)
    labels = db_model.fit_predict(X)
    labels = np.where(labels != -1, labels + 1, -1)
    
    n_noise = np.sum(labels == -1)
    n_labels = len(labels)
    noise_ratio = np.round(n_noise/n_labels, 3)

    mask = (labels != -1) # мы хотим исключить из анализа шум с меткой -1
    n_clusters = len(np.unique(labels[mask]))
    
    if n_clusters > 0:
        min_size = min(Counter(labels[mask]).values())
        max_size = max(Counter(labels[mask]).values())
    else:
        min_size, max_size = 0, 0
    
    if n_clusters >= 2 and len(labels[mask]) > n_clusters:
        silhouette = np.round(silhouette_score(X[mask], labels[mask]), 2)
        calinski_harabasz = np.round(calinski_harabasz_score(X[mask], labels[mask]), 2)
        davies_bouldin = np.round(davies_bouldin_score(X[mask], labels[mask]), 2)
    else:
        silhouette, calinski_harabasz, davies_bouldin = np.nan, np.nan, np.nan
    
    results = {'algorithm': 'dbscan', 'clusters': n_clusters,
               'min_size': min_size, 'max_size': max_size,
               'silhouette': silhouette, 'calinski_harabasz': calinski_harabasz, 
               'davies_bouldin': davies_bouldin, 'noise': noise_ratio}
    
    return results, labels 
    
def clusters_table(df, cluster_col):
    clusters_data = {}
    unique_clusters = sorted(df[cluster_col].unique())

    for c in unique_clusters:
        cities = df[df[cluster_col] == c].sort_values(by='Salary', ascending=False)['City'].values
        clusters_data[col_name] = pd.Series(cities)

    return pd.DataFrame(clusters_data).fillna('')


def ari_calc(df):
    models_dict = {'Hierarchical': df['Cluster_hierarchical'],
               'K-Means++': df['Cluster_kmeans'],
               'DBSCAN': df['Cluster_dbscan']}

    ari_matrix = pd.DataFrame(index=models_dict.keys(), columns=models_dict.keys(), dtype = np.float64)
    
    for x1, y1 in models_dict.items():
        for x2, y2 in models_dict.items():
            ari_matrix.loc[x1, x2] = adjusted_rand_score(y1, y2)

    return ari_matrix