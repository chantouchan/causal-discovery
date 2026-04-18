import streamlit as st
import pandas as pd
import numpy as np
import lingam
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib
import textwrap
import math

font_candidates = ['Hiragino Sans', 'Hiragino Kaku Gothic Pro', 'Arial Unicode MS', 'AppleGothic']
font_set = False
for f in font_candidates:
    try:
        matplotlib.font_manager.findfont(f, fallback_to_default=False)
        matplotlib.rcParams['font.family'] = f
        font_set = True
        break
    except:
        continue
if not font_set:
    matplotlib.rcParams['font.family'] = 'sans-serif'

st.set_page_config(page_title="Causal Discovery for Decision Making", layout="wide")
st.title("Causal Discovery for Decision Making")
st.caption("CSVをアップロードして、経営の因果構造を可視化します")

uploaded_file = st.file_uploader("CSVファイルをアップロード", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.subheader("データプレビュー")
    st.dataframe(df.head())

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    selected = st.multiselect("分析する変数を選択してください（3つ以上）", numeric_cols, default=numeric_cols[:5])
    threshold = st.slider("因果の強さフィルター（この値以下の矢印を非表示）", 0.0, 1.0, 0.1, 0.05)

    if len(selected) >= 3 and st.button("因果探索を実行"):
        data = df[selected].dropna()

        with st.spinner("計算中..."):
            model = lingam.DirectLiNGAM()
            model.fit(data)
            matrix = model.adjacency_matrix_

        st.subheader("因果グラフ")

        edges_list = []
        for i, name_from in enumerate(selected):
            for j, name_to in enumerate(selected):
                weight = matrix[j][i]
                if abs(weight) > threshold:
                    edges_list.append((name_from, name_to, weight))

        if len(edges_list) == 0:
            st.warning("表示できる因果関係がありません。フィルターを下げてみてください。")
        else:
            G = nx.DiGraph()
            for u, v, w in edges_list:
                G.add_edge(u, v, weight=w)

            fig, ax = plt.subplots(figsize=(18, 13))
            pos = nx.spring_layout(G, seed=42, k=5.0, iterations=200)

            abs_weights = [abs(w) for _, _, w in edges_list]
            log_weights = [math.log10(w + 1) for w in abs_weights]
            max_log = max(log_weights) if log_weights else 1
            min_log = min(log_weights) if log_weights else 0

            wrapped_labels = {}
            for node in G.nodes():
                label = str(node)
                if len(label) > 5:
                    wrapped_labels[node] = textwrap.fill(label, width=5)
                else:
                    wrapped_labels[node] = label

            nx.draw_networkx_nodes(G, pos, ax=ax, node_size=6000, node_color='white', edgecolors='#333333', linewidths=2.5)
            nx.draw_networkx_labels(G, pos, labels=wrapped_labels, ax=ax, font_size=10, font_family=matplotlib.rcParams['font.family'])

            rad = 0.2
            for idx, (u, v, w) in enumerate(edges_list):
                lw = log_weights[idx]
                if max_log == min_log:
                    width = 4.0
                else:
                    ratio = (lw - min_log) / (max_log - min_log)
                    width = 1.5 + ratio * 10.0

                if w > 0:
                    color = '#e74c3c'
                else:
                    color = '#3498db'

                nx.draw_networkx_edges(G, pos, ax=ax, edgelist=[(u, v)], width=width, edge_color=[color], arrows=True, arrowsize=35, arrowstyle='-|>', connectionstyle=f"arc3,rad={rad}", min_source_margin=35, min_target_margin=35)

                x1, y1 = pos[u]
                x2, y2 = pos[v]
                mx = (x1 + x2) / 2.0
                my = (y1 + y2) / 2.0
                dx = x2 - x1
                dy = y2 - y1
                nx_val = -dy
                ny_val = dx
                dist = math.sqrt(dx**2 + dy**2)
                if dist > 0:
                    nx_val /= dist
                    ny_val /= dist
                label_x = mx + nx_val * rad * dist * 0.5
                label_y = my + ny_val * rad * dist * 0.5
                ax.text(label_x, label_y, f"{w:.1f}", fontsize=9, ha='center', va='center', color=color, fontweight='bold')

            ax.set_title("Causal Graph（赤=正の因果 / 青=負の因果 / 線の太さ=因果の強さ）", fontsize=15)
            ax.axis('off')
            plt.tight_layout()
            st.pyplot(fig)

        st.subheader("因果係数テーブル")
        matrix_df = pd.DataFrame(matrix, columns=selected, index=selected)
        st.dataframe(matrix_df.style.format("{:.3f}"))
