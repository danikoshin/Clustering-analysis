import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import streamlit as st
from plots import vis_map, vis_3d, ari_heatmap, vis_boxplots, vis_metrics
from functions import load_data, standartization, hierarchical, kmeans, dbscan, ari_calc

st.set_page_config(page_title='Кластеризация городов', layout='wide')


@st.cache_data
def preprocess():
    df = load_data()
    X = standartization(df)
    res_hier, lbl_hier = hierarchical(X, n_clusters=6)
    res_kmeans, lbl_kmeans = kmeans(X, n_clusters=7)
    res_dbscan, lbl_dbscan = dbscan(X, eps=0.75, min_samples=5)

    df['Hierarchical'] = lbl_hier
    df['K-Means'] = lbl_kmeans
    df['DBSCAN'] = lbl_dbscan

    metrics_df = pd.DataFrame([res_hier, res_kmeans, res_dbscan]).set_index('algorithm')
    
    ari_matrix = ari_calc(df)
    
    return df, X, metrics_df, ari_matrix


df, X, metrics_df, ari_matrix = preprocess()

algorithm = st.sidebar.radio('Алгоритм', ['Hierarchical', 'K-Means', 'DBSCAN'])

if algorithm == 'Hierarchical':
    k = st.sidebar.slider('Число кластеров (K)', 2, 10, 6)
    res, labels = hierarchical(X, n_clusters=k)
elif algorithm == 'K-Means':
    k = st.sidebar.slider('Число кластеров (K)', 2, 10, 7)
    res, labels = kmeans(X, n_clusters=k)
else:
    eps = st.sidebar.slider('eps', 0.3, 1.5, 0.75, 0.05)
    min_s = st.sidebar.slider('min_samples', 2, 8, 5)
    res, labels = dbscan(X, eps=eps, min_samples=min_s)

df['Active_cluster'] = labels

df_cur = df.copy()
metrics_cur = metrics_df.copy()

df_cur[algorithm] = labels
metrics_cur.loc[res['algorithm']] = pd.Series(res).drop('algorithm')
ari_cur = ari_calc(df_cur)


tab_eda, tab_map, tab_3d, tab_metrics, tab_results, tab_conclusions = st.tabs(['EDA', 'Кластеризация на карте мира',
                                                                                '3D-визуализация', 'Сравнение метрик',
                                                                                'Результаты кластеризации', 'Выводы'])
with tab_eda:
        
    col1, col2 = st.columns(2)
    
    with col1:
        fig_corr, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(df[['Work', 'Price', 'Salary']].corr(), annot=True, cmap='Blues', ax=ax)
        ax.set_title('Корреляция признаков')
        st.pyplot(fig_corr)
        plt.close(fig_corr)

    with col2:
        st.subheader('Описательные статистики')
        st.dataframe(df[['Work', 'Price', 'Salary']].describe().round(1), width='stretch')
    
    st.markdown('---')


    _, col_center, _ = st.columns([0.5, 9, 0.5])
    
    with col_center:
        st.subheader('Распределение признаков в зависимости от региона')
    
        height, aspect = 2.6, 1.3
        g = sns.pairplot(
            df[['Work', 'Price', 'Salary', 'subregion']],
            hue='subregion',
            corner=True,
            height=height,
            aspect=aspect,
        )

        g.figure.set_size_inches(3 * height * aspect + 0.9, 3 * height + 0.9)

        sns.move_legend(g, 'upper right', bbox_to_anchor=(0.98, 0.95))

        g.figure.subplots_adjust(left=0.07, right=0.99, top=0.97, bottom=0.08)
        g.figure.set_dpi(150) 
    
        st.pyplot(g.figure, use_container_width=True)
        plt.close(g.figure)

        
with tab_map:
    st.plotly_chart(vis_map(df, 'Active_cluster', f'Карта кластеров ({algorithm})'), use_container_width=True)

with tab_3d:
    st.plotly_chart(vis_3d(df, 'Active_cluster', f'3D-пространство ({algorithm})'), use_container_width=True)

with tab_metrics:
    st.dataframe(metrics_cur, use_container_width=True)
    col1, col2 = st.columns([2, 1])
    with col1:
        st.pyplot(vis_metrics(metrics_cur))
    with col2:
        st.pyplot(ari_heatmap(ari_cur), width='content')

with tab_results:
    st.pyplot(vis_boxplots(df, 'Active_cluster'))
    
    clusters_data = {}
    
    for c in sorted(df['Active_cluster'].unique()):
        cities = (df[df['Active_cluster'] == c].sort_values(by='Salary', ascending=False)['City'].values)
        col_name = f'Cluster {c}'
        clusters_data[col_name] = pd.Series(cities)

    st.dataframe(pd.DataFrame(clusters_data).fillna(''), width='stretch', use_container_width=True)

with tab_conclusions:
    st.subheader('Итоговые выводы по сравнению алгоритмов')
    
    st.markdown("""
    **1. Иерархически кластерный анализ и K-Means показывают схожие результаты:**
    * Оба алгоритма минимизируют внутрикластерную дисперсию, поэтому выделили практически одинаковые гео-экономические группы: Северная Америка, Западная Европа, развивающиеся страны, сверхбогатые столицы. Метрика сходства ARI = 0.86.

    **2. Результаты алгоритма DBSCAN:**
    * Так как выборка маленькая и основная часть городов действительно плотно сосредоточена в двух крупных пространствах: развитые и развивающиеся страны. Внутри этих пространств расстояния между точками меньше заданного радиуса `eps = 0.75`, поэтому при `min_samples = 5` алгоритм объединил их в 2 больших кластера. Что интересно, шумом алгоритм посчитал выбросы по стоимости жизни: Скандинавию, Швейцарию, Токио, а также по рабочему времени: Гонконг, Тайбэй.

    **3. Выводы о применении алгоритмов:**
    * **Иерархический кластерный анализ:** лучше всего использовать на малых выборках, где логически можно обосновать иерархию. Алгоритм очень наглядный, так как дендрограмма сразу показывает структуру данных и позволяет обосновать выбор 6 кластеров без перебора параметров.
    * **K-Means:** показывает схожее разбиение, что и иерархическая кластеризация. При этом за счет жесткой привязки всех точек к центроидам он выделяет города-выбросы в отдельные маленькие кластеры, например, сверхбогатые Женева и Цюрих.
    * **DBSCAN:** на небольшой и неравномерной по плотности выборке плохо подходит для разделения на мелкие подгруппы, так как разделяет на 2 кластера. Однако DBSCAN отлично обнаружил аномалии, отнеся города-выбросы в шум.
    """)