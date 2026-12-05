from __future__ import annotations

import networkx as nx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from analysis import DataAvailabilityError, analyze_cohort, load_cid_dictionary, load_cohort


# Rose tones tuned for contrast in both Streamlit themes.
ROSE_SCALE = [
    "#FFD1EF",
    "#FF8DE6",
    "#E967C9",
    "#D646B2",
    "#963477"
]
ROSE_CATEGORICAL = [
    "#D646B2",
    "#E967C9",
    "#FF8DE6",
    "#A66AB5",
    "#E09A68",
    "#91A66F"
]


st.set_page_config(
    page_title="Rede de diagnósticos · SIH/SUS",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Carregando dados e calculando as análises...")
def get_analysis() -> tuple[dict, dict]:
    cohort, source_metadata = load_cohort()
    analysis = analyze_cohort(cohort, load_cid_dictionary())
    return analysis, source_metadata


def integer(value: int | float) -> str:
    return f"{value:,.0f}".replace(",", ".")


def decimal(value: int | float, digits: int = 2) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def centrality_chart(frame: pd.DataFrame, metric: str, title: str) -> go.Figure:
    top = frame.nlargest(15, metric).sort_values(metric, ascending=True).copy()
    top["Diagnóstico"] = top["Código"] + " · " + top["Descrição"]
    fig = px.bar(
        top,
        x=metric,
        y="Diagnóstico",
        orientation="h",
        color=metric,
        color_continuous_scale=ROSE_SCALE,
        hover_data={"Código": True, "Descrição": True, metric: ":,.4f"},
        title=title,
    )
    fig.update_layout(
        height=560,
        margin=dict(l=10, r=10, t=55, b=10),
        coloraxis_showscale=False,
        xaxis_title=metric,
        yaxis_title="",
    )
    return fig


@st.cache_data(show_spinner="Calculando posições da rede...")
def spring_positions(
    nodes: tuple[str, ...], edges: tuple[tuple[str, str, int], ...]
) -> dict[str, tuple[float, float]]:
    graph = nx.Graph()
    graph.add_nodes_from(nodes)
    graph.add_weighted_edges_from(edges, weight="weight")
    positions = nx.spring_layout(graph, seed=42, weight="weight")
    return {code: (float(point[0]), float(point[1])) for code, point in positions.items()}


def network_figure(
    analysis: dict,
    graph: nx.Graph,
    *,
    edge_limit: int | None = None,
) -> go.Figure:
    if edge_limit is not None:
        strongest = sorted(
            graph.edges(data=True), key=lambda edge: edge[2]["weight"], reverse=True
        )[:edge_limit]
        visible_graph = nx.Graph()
        visible_graph.add_edges_from(strongest)
        visible_graph.add_nodes_from(node for node in graph if graph.degree(node) == 0)
        graph = visible_graph

    positions = spring_positions(
        tuple(graph.nodes()),
        tuple(
            (source, target, int(attributes["weight"]))
            for source, target, attributes in graph.edges(data=True)
        ),
    )
    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    for source, target in graph.edges():
        edge_x.extend([positions[source][0], positions[target][0], None])
        edge_y.extend([positions[source][1], positions[target][1], None])

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        mode="lines",
        line=dict(width=0.65, color="rgba(95, 113, 126, 0.25)"),
        hoverinfo="skip",
        name="Coocorrências",
    )

    metrics = analysis["metrics"].set_index("Código")
    codes = list(graph.nodes())
    node_trace = go.Scatter(
        x=[positions[code][0] for code in codes],
        y=[positions[code][1] for code in codes],
        mode="markers",
        text=[
            f"<b>{code}</b> — {metrics.loc[code, 'Descrição']}<br>"
            f"Grau: {int(metrics.loc[code, 'Grau'])}<br>"
            f"Força: {int(metrics.loc[code, 'Força'])}<br>"
            f"Comunidade: {int(metrics.loc[code, 'Comunidade'])}"
            for code in codes
        ],
        hovertemplate="%{text}<extra></extra>",
        marker=dict(
            size=[
                max(7, min(24, 6 + float(metrics.loc[code, "Força"]) ** 0.5))
                for code in codes
            ],
            color=[int(metrics.loc[code, "Comunidade"]) for code in codes],
            colorscale="Turbo",
            opacity=0.9,
            line=dict(width=0.5, color="white"),
            colorbar=dict(title="Comunidade"),
        ),
        name="Diagnósticos",
    )
    fig = go.Figure(data=[edge_trace, node_trace])
    fig.update_layout(
        height=740,
        margin=dict(l=5, r=5, t=15, b=5),
        showlegend=False,
        plot_bgcolor="white",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        hovermode="closest",
    )
    return fig


st.title("Coocorrência de diagnósticos em internações por insuficiência cardíaca")
st.caption("SIH/SUS · Rio de Janeiro · janeiro a dezembro de 2025")

with st.sidebar:
    st.header("Recorte da pesquisa")
    st.markdown(
        "**População:** internações com diagnóstico principal I50  \n"
        "**Unidade:** AIH/internação  \n"
        "**Nós:** diagnósticos secundários CID-10  \n"
        "**Arestas:** diagnósticos presentes na mesma AIH"
    )
    st.divider()
    st.caption(
        "Coocorrência indica presença conjunta no mesmo registro. Não representa "
        "causalidade, sequência temporal ou associação entre pacientes."
    )

try:
    data, source_metadata = get_analysis()
except DataAvailabilityError as error:
    st.error("Não foi possível carregar todos os dados necessários.")
    st.write(str(error))
    st.info(
        "A aplicação procura os arquivos mensais em `streamlit/dados_sih_cache/` "
        "e em `dados_sih_cache/` na raiz do projeto."
    )
    st.stop()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

overall = data["overall"]
top_degree = data["metrics_by_degree"].iloc[0]
top_strength = data["metrics_by_strength"].iloc[0]
top_betweenness = data["metrics_by_betweenness"].iloc[0]

metric_columns = st.columns(5)
metric_cards = [
    ("Internações I50", integer(overall["Internações selecionadas"])),
    ("Nós", integer(overall["Nós"])),
    ("Arestas", integer(overall["Arestas"])),
    ("Componentes", integer(overall["Componentes conectados"])),
    ("Comunidades", integer(overall["Número de comunidades Louvain"])),
]
for column, (label, value) in zip(metric_columns, metric_cards):
    column.metric(label, value)

summary_tab, centrality_tab, pairs_tab, community_tab, network_tab, methods_tab = st.tabs(
    ["Resumo", "Centralidade", "Coocorrências e O/E", "Comunidades", "Rede", "Dados e método"]
)

with summary_tab:
    st.subheader("Principais resultados calculados nesta execução")
    c1, c2, c3 = st.columns(3)
    c1.metric("Maior grau", f"{top_degree['Código']} · {top_degree['Grau']}")
    c2.metric("Maior força", f"{top_strength['Código']} · {integer(top_strength['Força'])}")
    c3.metric("Maior intermediação", f"{top_betweenness['Código']} · {decimal(top_betweenness['Intermediação'], 4)}")

    left, right = st.columns([1.05, 0.95])
    with left:
        st.markdown("#### Estrutura geral")
        summary = pd.DataFrame(
            {"Indicador": list(overall), "Valor": [
                decimal(value, 4) if isinstance(value, float) else integer(value)
                for value in overall.values()
            ]}
        )
        st.dataframe(summary, hide_index=True, width="stretch")
        st.markdown(
            f"O O/E global da rede é **{decimal(data['global_oe'], 3)}**. "
            "Essa linha de base considera todos os pares possíveis entre diagnósticos, "
            "inclusive os pares sem coocorrência."
        )
    with right:
        st.plotly_chart(
            centrality_chart(data["metrics_by_degree"], "Grau", "15 maiores graus"),
            width="stretch",
        )

    d1, d2 = st.columns(2)
    with d1:
        st.plotly_chart(
            px.bar(data["degree_distribution"], x="Grau", y="Diagnósticos", title="Distribuição do grau", color_discrete_sequence=ROSE_CATEGORICAL),
            width="stretch",
        )
    with d2:
        st.plotly_chart(
            px.bar(data["edge_weight_distribution"], x="Coocorrências", y="Pares", title="Distribuição dos pesos das arestas", color_discrete_sequence=ROSE_CATEGORICAL),
            width="stretch",
        )

with centrality_tab:
    st.subheader("Rankings de centralidade")
    measure = st.selectbox(
        "Métrica",
        ["Grau", "Força", "Intermediação"],
        help="Grau conta vizinhos; força soma os pesos; intermediação usa caminhos mínimos sem ponderação de distância.",
    )
    rank_map = {
        "Grau": (data["metrics_by_degree"], data["degree_by_class"]),
        "Força": (data["metrics_by_strength"], data["strength_by_class"]),
        "Intermediação": (data["metrics_by_betweenness"], data["betweenness_by_class"]),
    }
    all_rank, class_rank = rank_map[measure]
    st.plotly_chart(centrality_chart(all_rank, measure, f"15 maiores valores de {measure.lower()}"), width="stretch")
    rank_view = st.radio("Exibir", ["Rede completa", "Por classe analítica"], horizontal=True)
    if rank_view == "Por classe analítica":
        class_columns = list(dict.fromkeys([
            "Classe", "Posição na classe", "Código", "Descrição", measure, "Grau", "Força"
        ]))
        st.dataframe(
            class_rank[class_columns],
            hide_index=True,
            width="stretch",
        )
    else:
        st.dataframe(
            all_rank[["Código", "Descrição", "Classe", "Grau", "Força", "Intermediação", "Comunidade"]],
            hide_index=True,
            width="stretch",
        )
    st.download_button(
        "Baixar métricas da rede (CSV)",
        data=data["metrics"].to_csv(index=False).encode("utf-8-sig"),
        file_name="metricas_rede_ic_sih_sus_rj_2025.csv",
        mime="text/csv",
    )

with pairs_tab:
    st.subheader("Pares de diagnósticos e coocorrência observada versus esperada")
    st.caption(
        "O esperado para um par é frequência₁ × frequência₂ / número de AIHs elegíveis. "
        "O/E acima de 1 indica ocorrência conjunta maior que essa referência simplificada."
    )
    pair_tabs = st.tabs(["Pares", "Comparação por classe", "Vizinhanças"])
    with pair_tabs[0]:
        minimum_count = st.slider(
            "Coocorrência mínima no ranking", min_value=1, max_value=20, value=5,
            help="O notebook usa 5 como mínimo para os rankings O/E; altere para explorar outros limiares.",
        )
        ranking_measure = st.selectbox("Ordenar pares por", ["O/E", "Coocorrências", "Jaccard"], key="pair_sort")
        pairs = data["pair_oe"].loc[data["pair_oe"]["Observado"] >= minimum_count].copy()
        sort_column = {"O/E": "O/E", "Coocorrências": "Observado", "Jaccard": "Jaccard"}[ranking_measure]
        pairs = pairs.sort_values(sort_column, ascending=False).head(50)
        st.dataframe(
            pairs[["Código 1", "Descrição 1", "Código 2", "Descrição 2", "Observado", "Esperado", "O/E", "O/E relativo ao global", "Jaccard"]],
            hide_index=True,
            width="stretch",
        )
        st.download_button(
            "Baixar pares O/E (CSV)",
            data=data["pair_oe"].to_csv(index=False).encode("utf-8-sig"),
            file_name="pares_observado_esperado_rj_2025.csv",
            mime="text/csv",
        )
        st.markdown(f"O/E global da rede: **{decimal(data['global_oe'], 3)}**.")

        st.markdown("#### Pares com maior peso")
        st.dataframe(data["edge_table"].head(20), hide_index=True, width="stretch")

        st.markdown("#### Jaccard por frequências mínimas")
        threshold = st.select_slider(
            "Mínimo de coocorrências", options=[1, 2, 5, 10, 20], value=5, key="jaccard_threshold"
        )
        jaccard_pairs = data["edge_table"].loc[data["edge_table"]["Coocorrências"] >= threshold]
        jaccard_pairs = jaccard_pairs.sort_values(["Jaccard", "Coocorrências"], ascending=False).head(10)
        st.caption(f"Pares elegíveis: {int((data['edge_table']['Coocorrências'] >= threshold).sum()):,}".replace(",", "."))
        st.dataframe(jaccard_pairs, hide_index=True, width="stretch")

    with pair_tabs[1]:
        st.metric("O/E global (linha de base)", decimal(data["global_oe"], 3))
        st.markdown(
            "O esperado agregado considera todos os pares possíveis de cada combinação de classes, "
            "inclusive os que não formaram arestas. As somas são conferidas contra o total global."
        )
        class_oe = data["class_oe"]
        st.plotly_chart(
            px.bar(class_oe, x="O/E relativo ao global", y="Par de classes", orientation="h", title="O/E por combinação de classes", color="O/E relativo ao global", color_continuous_scale=ROSE_SCALE),
            width="stretch",
        )
        st.dataframe(class_oe, hide_index=True, width="stretch")

    with pair_tabs[2]:
        preferred = [code for code in ["I10", "I159", "J189", "R570"] if code in data["graph"]]
        all_codes = sorted(data["graph"].nodes())
        starting_code = "I10" if "I10" in all_codes else all_codes[0]
        chosen_code = st.selectbox(
            "Diagnóstico", all_codes, index=all_codes.index(starting_code),
            format_func=lambda code: f"{code} — {data['metrics'].set_index('Código').loc[code, 'Descrição']}",
        )
        pair_table = data["pair_oe"]
        neighbors_df = pair_table.loc[
            (pair_table["Código 1"] == chosen_code)
            | (pair_table["Código 2"] == chosen_code)
        ].copy()
        if not neighbors_df.empty:
            neighbors_df = neighbors_df.sort_values("Observado", ascending=False).head(20)
            st.dataframe(
                neighbors_df[["Código 1", "Descrição 1", "Frequência 1", "Código 2", "Descrição 2", "Frequência 2", "Observado", "Esperado", "O/E", "O/E relativo ao global", "Jaccard"]],
                hide_index=True,
                width="stretch",
            )
            st.caption("A seleção inclui I10, I159, J189 e R570, destacados no notebook, além dos demais diagnósticos da rede.")
        else:
            st.info("Este diagnóstico não tem vizinhos na rede.")

with community_tab:
    st.subheader("Comunidades de Louvain")
    st.caption("Partições estruturais da rede; não equivalem automaticamente a grupos clínicos validados.")
    qc1, qc2, qc3 = st.columns(3)
    qc1.metric("Comunidades", integer(overall["Número de comunidades Louvain"]))
    qc2.metric("Modularidade (seed 42)", decimal(overall["Modularidade Louvain"], 4))
    qc3.metric("Modularidade média (20 seeds)", decimal(data["sensitivity"]["modularity_Q"].mean(), 4) if not data["sensitivity"].empty else "—")
    st.markdown("#### Maiores comunidades")
    st.dataframe(data["community_table"].head(20), hide_index=True, width="stretch")

    if not data["sensitivity"].empty:
        st.markdown("#### Sensibilidade à semente aleatória")
        sensitivity = data["sensitivity"]
        summary = pd.DataFrame({
            "Medida": ["Número de comunidades", "Modularidade", "Maior comunidade", "Nós nas seis maiores (%)"],
            "Mínimo": [sensitivity["n_communities"].min(), sensitivity["modularity_Q"].min(), sensitivity["largest_group"].min(), sensitivity["top_six_percentage"].min()],
            "Média": [sensitivity["n_communities"].mean(), sensitivity["modularity_Q"].mean(), sensitivity["largest_group"].mean(), sensitivity["top_six_percentage"].mean()],
            "Máximo": [sensitivity["n_communities"].max(), sensitivity["modularity_Q"].max(), sensitivity["largest_group"].max(), sensitivity["top_six_percentage"].max()],
        })
        st.dataframe(summary, hide_index=True, width="stretch")
        with st.expander("Ver as 20 execuções"):
            st.dataframe(sensitivity, hide_index=True, width="stretch")

    st.markdown("#### Composição por família clínica")
    community_ids = data["community_table"]["Comunidade"].tolist()
    selected_community = st.selectbox("Comunidade", community_ids)
    composition = data["community_composition"].loc[
        data["community_composition"]["Comunidade"] == selected_community
    ]
    st.dataframe(composition, hide_index=True, width="stretch")
    st.plotly_chart(
        px.bar(composition, x="Quantidade", y="Família clínica", orientation="h", title=f"Comunidade {selected_community}: famílias clínicas", color="Família clínica", color_discrete_sequence=ROSE_CATEGORICAL),
        width="stretch",
    )
    st.plotly_chart(
        px.histogram(data["community_size_distribution"], x="Nós", nbins=25, title="Distribuição dos tamanhos das comunidades", color_discrete_sequence=ROSE_CATEGORICAL),
        width="stretch",
    )

with network_tab:
    st.subheader("Visualizações da rede")
    visualization = st.radio(
        "Recorte da rede",
        ["Rede completa", "Maior componente", "30 maiores coocorrências"],
        horizontal=True,
    )
    if visualization == "Rede completa":
        chosen_graph = data["graph"]
        limit = None
    elif visualization == "Maior componente":
        chosen_graph = data["largest_graph"]
        limit = None
    else:
        chosen_graph = data["graph"]
        limit = 30
    n1, n2 = st.columns(2)
    n1.metric("Nós no recorte", integer(chosen_graph.number_of_nodes()))
    n2.metric("Arestas no recorte", integer(chosen_graph.number_of_edges() if limit is None else min(limit, chosen_graph.number_of_edges())))
    st.plotly_chart(network_figure(data, chosen_graph, edge_limit=limit), width="stretch", config={"scrollZoom": True})
    st.caption("O tamanho do nó representa a força. A cor representa a comunidade Louvain. Passe o cursor sobre um nó para ver suas métricas.")

with methods_tab:
    st.subheader("População e critérios de seleção")
    st.markdown(
        "Foram usados arquivos de AIH Reduzida (RD) do SIH/SUS, de janeiro a dezembro de 2025, "
        "no estado do Rio de Janeiro. A população inclui registros cujo diagnóstico principal "
        "começa com `I50`. Os nós incluem diagnósticos secundários em formato CID-10 válido, "
        "excluindo códigos I50 e duplicidades na mesma AIH."
    )
    st.dataframe(
        pd.DataFrame({"Critério de limpeza": list(data["cleaning_summary"]), "Quantidade": list(data["cleaning_summary"].values())}),
        hide_index=True,
        width="stretch",
    )
    st.subheader("Definições analíticas")
    st.markdown(
        "- **Peso da aresta:** número de AIHs em que o par coocorre.\n"
        "- **Jaccard:** coocorrência dividida pelo número de AIHs em que pelo menos um dos diagnósticos aparece.\n"
        "- **Esperado por par:** frequência do diagnóstico 1 × frequência do diagnóstico 2 / AIHs elegíveis.\n"
        "- **O/E:** valor observado dividido pelo esperado; é uma referência descritiva de independência.\n"
        "- **O/E global:** referência calculada sobre todos os pares possíveis, incluindo pares sem aresta.\n"
        "- **O/E por classe:** soma o esperado sobre todos os pares possíveis de cada combinação de classes.\n"
        "- **Intermediação:** calculada sem ponderação de distância (`weight=None`).\n"
        "- **Louvain:** rede ponderada, resolução 1, seed 42; sensibilidade em 20 seeds."
    )
    st.subheader("Arquivos usados")
    st.json(source_metadata)
    missing_codes = data["codes_without_dictionary_match"]
    st.write(f"Códigos sem correspondência no dicionário CID-10: {len(missing_codes)}.")
    if missing_codes:
        with st.expander("Ver códigos sem correspondência"):
            st.write(", ".join(missing_codes))

st.divider()
st.caption(
    "Fonte: SIH/SUS · arquivos mensais RD · RJ/2025. "
    f"AIHs elegíveis para a rede: {integer(data['eligible_admissions'])}; "
    f"AIHs com I10: {integer(data['i10_admissions'])} ({decimal(data['i10_percentage'])}%)."
)
