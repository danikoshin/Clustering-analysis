import matplotlib.pyplot as plt
import plotly.express as px
import seaborn as sns


def vis_map(df, cluster_col, title):
    df_plot = df.copy()
    df_plot[cluster_col] = df_plot[cluster_col].astype('str')
    order = sorted(df_plot[cluster_col].unique(), key=lambda x: int(x))
    
    fig = px.scatter_geo(data_frame=df_plot, lat='lat', lon='lng',
                         
                         color=cluster_col, size='Salary',
                         
                         category_orders = {cluster_col: order},
                         color_discrete_map = {'-1': 'black'},
    
                         hover_name = 'City', hover_data = ['Work', 'Price', 'Salary'],
    
                         projection = 'natural earth', scope = 'world',
                         title=title)
    
    fig.update_traces(marker={'opacity': 0.9, 'line': {'width':1, 'color':'white'}})
    
    fig.update_geos(showcountries=True, countrycolor='lightgray', countrywidth=0.5,
                    showcoastlines=True, coastlinecolor='gray',
                    showland=True, landcolor='whitesmoke', 
                    showocean=True, oceancolor='aliceblue',
                    showlakes=True, lakecolor='aliceblue')
    
    fig.update_layout(height=550,
                      margin=dict(l=0, r=0, t=50, b=0),
                      legend_title_text='Кластер')
    
    return fig

def vis_3d(df, cluster_col, title):
    df_plot = df.copy()
    df_plot[cluster_col] = df_plot[cluster_col].astype('str')
    order = sorted(df_plot[cluster_col].unique(), key=lambda x: int(x))

    fig = px.scatter_3d(data_frame=df_plot, x='Work', y='Price', z='Salary',
                       color=cluster_col, hover_name='City', hover_data=['subregion'],
                       category_orders={cluster_col: order}, color_discrete_map={'-1': 'black'},
                       opacity=0.85,
                       title=title)

    fig.update_traces(marker=dict(size=6))
    fig.update_layout(height=650, margin=dict(l=0, r=0, t=50, b=0), legend_title_text='Кластер')
    
    return fig

def vis_metrics(metrics_df):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    cols = [('silhouette', 'Silhouette'),
            ('calinski_harabasz', 'Calinski-Harabasz'),
            ('davies_bouldin', 'Davies-Bouldin')]
    
    for i, (col, title) in enumerate(cols):
        sns.barplot(x=metrics_df.index, y=metrics_df[col],
                    hue=metrics_df.index, legend=False,
                    palette='viridis', ax=axes[i])
        
        axes[i].set_title(title, fontsize=11)
        axes[i].set_xlabel('Алгоритм')
        axes[i].set_ylabel('Значение')
        axes[i].grid(axis='y', alpha=0.4)
    plt.tight_layout()
    
    return fig

def ari_heatmap(ari_matrix):
    fig = plt.figure(figsize=(5, 4))
    sns.heatmap(ari_matrix, annot = True)
    plt.title('Сравнение алгоритмов по метрике ARI')
    plt.tight_layout()
    
    return fig


def vis_boxplots(df, cluster_col):
    df_plot = df.copy()
    df_plot['order'] = df_plot[cluster_col]
    df_plot = df_plot.sort_values('order')

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for i, col in enumerate(['Work', 'Price', 'Salary']):
        sns.boxplot(data=df_plot, x=cluster_col, y=col, ax=axes[i])
        axes[i].set_title(col)
        axes[i].set_xlabel('Кластер')
        axes[i].grid(axis='y', alpha=0.5)
    plt.tight_layout()
    
    return fig
