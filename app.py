import streamlit as st
import pandas as pd
import numpy as np
import lingam
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib
import textwrap
import math

# フォント設定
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

st.set_page_config(page_title="因果探索 for 経営意思決定", layout="wide")
st.title("🔍 因果探索 for 経営意思決定")
st.caption("データから因果構造を可視化し、経営判断を支援します")

# === デモデータ生成（阪急阪神百貨店 物流部想定） ===
def generate_demo_data(n=365):
    np.random.seed(42)
    # 基礎変数
    人員数 = np.random.normal(120, 15, n).clip(80, 160).astype(int)
    残業時間 = np.random.normal(25, 8, n).clip(0, 60).round(1)

    # 人員が多いと倉庫稼働率が上がる
    倉庫稼働率 = (55 + 0.2 * 人員数 + 3 * np.random.randn(n)).clip(50, 98).round(1)

    # 人員と残業が多いと配送件数が増える
    配送件数 = (500 + 3.5 * 人員数 + 8 * 残業時間 + 30 * np.random.randn(n)).clip(300, 1500).astype(int)

    # 配送件数が多いと配送コストが上がる
    配送コスト万円 = (200 + 0.15 * 配送件数 + 0.5 * 残業時間 + 10 * np.random.randn(n)).clip(100, 500).round(1)

    # 倉庫稼働率が高いと在庫回転率が上がる
    在庫回転率 = (2 + 0.06 * 倉庫稼働率 - 0.005 * 残業時間 + 0.3 * np.random.randn(n)).clip(1, 12).round(2)

    # 配送件数が多いとリードタイムが伸びる、人員が多いと短くなる
    配送リードタイム日 = (5 + 0.002 * 配送件数 - 0.02 * 人員数 + 0.3 * np.random.randn(n)).clip(1, 10).round(1)

    # リードタイムが長いと返品率が上がる
    返品率 = (1 + 0.5 * 配送リードタイム日 - 0.01 * 人員数 + 0.3 * np.random.randn(n)).clip(0.5, 10).round(2)

    # 配送件数が多く返品率が低いと売上が上がる
    売上百万円 = (50 + 0.05 * 配送件数 - 3 * 返品率 + 5 * np.random.randn(n)).clip(20, 200).round(1)

    # リードタイムが短く返品率が低いと顧客満足度が上がる
    顧客満足度 = (70 - 2 * 配送リードタイム日 - 1.5 * 返品率 + 0.01 * 売上百万円 + 3 * np.random.randn(n)).clip(30, 100).round(1)

    return pd.DataFrame({
        "人員数": 人員数,
        "残業時間h": 残業時間,
        "倉庫稼働率%": 倉庫稼働率,
        "配送件数": 配送件数,
        "配送コスト万円": 配送コスト万円,
        "在庫回転率": 在庫回転率,
        "配送リードタイム日": 配送リードタイム日,
        "返品率%": 返品率,
        "売上百万円": 売上百万円,
        "顧客満足度": 顧客満足度,
    })

# === サイドバー ===
st.sidebar.header("📁 データ設定")
data_source = st.sidebar.radio("データソース", ["デモデータ（物流部想定）", "CSVアップロード"])

if data_source == "デモデータ（物流部想定）":
    df = generate_demo_data()
    st.sidebar.success("デモデータ（365日分）を読み込みました")
    st.sidebar.caption("阪急阪神百貨店 物流部を想定した仮想データです")
else:
    uploaded_file = st.file_uploader("CSVファイルをアップロード", type=["csv"])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.sidebar.success(f"{len(df)}件 読み込みました")
    else:
        st.info("左のサイドバーからCSVをアップロードしてください。")
        st.stop()

# === データプレビュー ===
st.subheader("📊 データプレビュー")
c1, c2, c3 = st.columns(3)
c1.metric("レコード数", f"{len(df):,}件")
c2.metric("変数の数", f"{len(df.columns)}個")
c3.metric("欠損値", f"{df.isnull().sum().sum()}個")
st.dataframe(df.head(20), hide_index=True, height=300)

# === 分析設定 ===
st.subheader("⚙️ 分析設定")
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
selected = st.multiselect("分析する変数を選択してください（3つ以上）", numeric_cols, default=numeric_cols)
threshold = st.slider("因果の強さフィルター（この値以下の矢印を非表示）", 0.0, 1.0, 0.1, 0.05)

if len(selected) >= 3 and st.button("🔍 因果探索を実行", type="primary"):
    data = df[selected].dropna()
    with st.spinner("因果構造を分析中..."):
        model = lingam.DirectLiNGAM()
        model.fit(data)
        matrix = model.adjacency_matrix_

    st.subheader("🕸️ 因果グラフ")
    edges_list = []
    for i, name_from in enumerate(selected):
        for j, name_to in enumerate(selected):
            w = matrix[j][i]
            if abs(w) > threshold:
                edges_list.append((name_from, name_to, w))

    if not edges_list:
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

        wrapped_labels = {node: textwrap.fill(str(node), 6) if len(str(node)) > 6 else str(node) for node in G.nodes()}

        nx.draw_networkx_nodes(G, pos, ax=ax, node_size=6000, node_color='white', edgecolors='#333333', linewidths=2.5)
        nx.draw_networkx_labels(G, pos, labels=wrapped_labels, ax=ax, font_size=10, font_family=matplotlib.rcParams['font.family'])

        rad = 0.2
        for idx, (u, v, w) in enumerate(edges_list):
            lw = log_weights[idx]
            width = 4.0 if max_log == min_log else 1.5 + ((lw - min_log) / (max_log - min_log)) * 10.0
            color = '#e74c3c' if w > 0 else '#3498db'

            nx.draw_networkx_edges(G, pos, ax=ax, edgelist=[(u, v)], width=width, edge_color=[color], arrows=True, arrowsize=35, arrowstyle='-|>', connectionstyle=f"arc3,rad={rad}", min_source_margin=35, min_target_margin=35)

            x1, y1 = pos[u]
            x2, y2 = pos[v]
            mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            dx, dy = x2 - x1, y2 - y1
            dist = math.sqrt(dx**2 + dy**2)
            if dist > 0:
                nx_val, ny_val = -dy / dist, dx / dist
            else:
                nx_val, ny_val = 0, 0
            label_x = mx + nx_val * rad * dist * 0.5
            label_y = my + ny_val * rad * dist * 0.5

            ax.text(label_x, label_y, f"{w:.2f}", fontsize=9, ha='center', va='center', color=color, fontweight='bold')

        ax.set_title("因果グラフ（赤=正の因果 / 青=負の因果 / 線の太さ=因果の強さ）", fontsize=15)
        ax.axis('off')
        plt.tight_layout()
        st.pyplot(fig)

    st.subheader("📋 因果係数テーブル")
    matrix_df = pd.DataFrame(matrix, columns=selected, index=selected)
    st.dataframe(matrix_df.style.format("{:.3f}"))

    # === 因果の解釈 ===
    st.subheader("💡 主要な因果関係")
    sorted_edges = sorted(edges_list, key=lambda x: abs(x[2]), reverse=True)
    for u, v, w in sorted_edges[:10]:
        direction = "正の因果（増やすと上がる）" if w > 0 else "負の因果（増やすと下がる）"
        icon = "🔴" if w > 0 else "🔵"
        st.write(f"{icon} **{u}** → **{v}**：係数 {w:.3f}（{direction}）")

st.divider()
st.caption("© 2026 因果探索 for 経営意思決定")
