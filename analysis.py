"""Reusable data loading and analysis for the SIH/SUS heart failure network.

The cohort and network definitions in this module follow
``notebook_IC_final.ipynb`` (RJ, 2025, primary diagnosis I50).
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd


YEAR = 2025
STATE = "RJ"
GROUP = "RD"
MONTHS = tuple(range(1, 13))
SECONDARY_COLUMNS = tuple(f"DIAGSEC{i}" for i in range(1, 10))
REQUIRED_COLUMNS = ("DIAG_PRINC", *SECONDARY_COLUMNS)
CID10_PATTERN = re.compile(r"[A-Z]\d{2}\d?")
CLASS_GROUPS = {
    "Comorbidades": "Comorbidade/fator de risco",
    "Manifestações clínicas": "Manifestação ou complicação",
    "Complicações agudas": "Manifestação ou complicação",
    "Infecções": "Infecção/outros",
    "Outras condições": "Infecção/outros",
}


class DataAvailabilityError(RuntimeError):
    """Raised when one or more required local monthly files are unavailable."""


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _cache_directories() -> tuple[Path, ...]:
    # Both locations exist in this project. Prefer the Streamlit-local cache,
    # then use the project cache so the app does not depend on the CWD.
    relative = Path("dados_sih_cache") / GROUP / str(YEAR) / STATE
    return (Path(__file__).resolve().parent / relative, _project_root() / relative)


def _parquet_for_month(month: int) -> Path | None:
    filename = f"RD_{STATE}_{YEAR}_{month:02d}.parquet"
    return next((directory / filename for directory in _cache_directories()
                 if (directory / filename).is_file()), None)


def _read_month(path: Path) -> pd.DataFrame:
    """Read only the ten notebook columns and tolerate absent secondary fields."""
    import pyarrow.parquet as pq

    available = set(pq.ParquetFile(path).schema_arrow.names)
    if "DIAG_PRINC" not in available:
        raise DataAvailabilityError(f"{path} não contém DIAG_PRINC.")
    columns = [column for column in REQUIRED_COLUMNS if column in available]
    return pd.read_parquet(path, columns=columns).reindex(columns=REQUIRED_COLUMNS)


def load_cohort(*, download_missing: bool = False) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load the fixed 2025/RJ cohort from Parquet files.

    Missing months are reported without network access by default. Set
    ``download_missing=True`` to fetch only missing months through PySUS and
    persist their reduced Parquet files in ``streamlit/dados_sih_cache``.
    """
    cache_dir = _cache_directories()[0]
    cache_dir.mkdir(parents=True, exist_ok=True)
    frames: list[pd.DataFrame] = []
    missing: list[int] = []
    source_files: list[str] = []
    total_records = 0

    for month in MONTHS:
        path = _parquet_for_month(month)
        if path is None:
            missing.append(month)
            continue
        source_files.append(str(path))
        frame = _read_month(path)
        total_records += len(frame)
        principal = frame["DIAG_PRINC"].astype("string").str.strip().str.upper()
        cohort_month = frame.loc[principal.str.startswith("I50", na=False)].copy()
        cohort_month["UF_ORIGEM"] = STATE
        cohort_month["ANO_COMPETENCIA"] = YEAR
        cohort_month["MES_COMPETENCIA"] = month
        frames.append(cohort_month)

    if missing and download_missing:
        try:
            import pysus
        except ImportError as exc:
            raise DataAvailabilityError(
                "PySUS não está instalado; não é possível baixar as competências "
                f"ausentes: {', '.join(f'{m:02d}/{YEAR}' for m in missing)}."
            ) from exc

        for month in missing:
            try:
                frame = pysus.ftp.sih(
                    state=STATE, year=YEAR, month=month, group=GROUP,
                    as_dataframe=True,
                )
                if frame is None or frame.empty:
                    raise ValueError("arquivo vazio ou sem registros")
                if "DIAG_PRINC" not in frame.columns:
                    raise KeyError("DIAG_PRINC não encontrado")
                frame = frame.reindex(columns=REQUIRED_COLUMNS)
                path = cache_dir / f"RD_{STATE}_{YEAR}_{month:02d}.parquet"
                frame.to_parquet(path, index=False)
                source_files.append(str(path))
                total_records += len(frame)
                principal = frame["DIAG_PRINC"].astype("string").str.strip().str.upper()
                cohort_month = frame.loc[principal.str.startswith("I50", na=False)].copy()
                cohort_month["UF_ORIGEM"] = STATE
                cohort_month["ANO_COMPETENCIA"] = YEAR
                cohort_month["MES_COMPETENCIA"] = month
                frames.append(cohort_month)
            except Exception as exc:
                raise DataAvailabilityError(
                    f"Não foi possível obter {month:02d}/{YEAR} ({STATE}): {exc}"
                ) from exc

    if missing and not download_missing:
        labels = ", ".join(f"{month:02d}/{YEAR}" for month in missing)
        raise DataAvailabilityError(
            f"Faltam arquivos SIH/SUS para {labels}. Coloque os Parquet em "
            f"{cache_dir} ou chame load_cohort(download_missing=True) para obtê-los via PySUS."
        )

    if not frames:
        raise DataAvailabilityError("Nenhuma internação I50 foi encontrada.")

    cohort = pd.concat(frames, ignore_index=True, sort=False)
    metadata = {
        "year": YEAR,
        "state": STATE,
        "months": len(MONTHS),
        "source_records": total_records,
        "selected_admissions": len(cohort),
        "cache_directory": str(cache_dir),
        "source_files": source_files,
    }
    return cohort, metadata


def load_cid_dictionary(path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Load the project's reviewed CID-10 dictionary with stable path handling."""
    dictionary_path = Path(path) if path else (
        Path(__file__).resolve().parent / "dicionario_cid10_pesquisa_revisado.json"
    )
    if not dictionary_path.is_file():
        raise FileNotFoundError(f"Dicionário CID-10 não encontrado: {dictionary_path}")
    with dictionary_path.open(encoding="utf-8") as file:
        return json.load(file)


def _describe(dictionary: dict[str, dict[str, Any]], code: str, key: str,
              fallback: str) -> str:
    return dictionary.get(code, {}).get(key, fallback)


def analyze_cohort(
    cohort: pd.DataFrame,
    dictionary: dict[str, dict[str, Any]],
    *,
    run_sensitivity: bool = True,
) -> dict[str, Any]:
    """Apply the notebook's cleaning, graph, metrics, Louvain and summaries."""
    df = cohort.copy()
    secondary = (
        df[list(SECONDARY_COLUMNS)]
        .astype("string")
        .apply(lambda column: column.str.strip().str.upper())
        .replace("", pd.NA)
    )
    valid = secondary.apply(lambda column: column.str.fullmatch(CID10_PATTERN, na=False))
    is_i50 = secondary.apply(lambda column: column.str.startswith("I50", na=False))
    cleaned = secondary.where(valid & ~is_i50)
    diagnoses_per_admission = cleaned.apply(
        lambda row: sorted(set(row.dropna())), axis=1
    )
    df["DIAGNOSTICOS_SECUNDARIOS"] = diagnoses_per_admission

    edge_counts: Counter[tuple[str, str]] = Counter()
    admissions_by_diagnosis: dict[str, set[int]] = {}
    graph = nx.Graph()
    for index, diagnoses in enumerate(diagnoses_per_admission):
        graph.add_nodes_from(diagnoses)
        for code in diagnoses:
            admissions_by_diagnosis.setdefault(code, set()).add(index)
        edge_counts.update(combinations(diagnoses, 2))

    for (source, target), cooccurrences in edge_counts.items():
        n_source = len(admissions_by_diagnosis[source])
        n_target = len(admissions_by_diagnosis[target])
        graph.add_edge(
            source, target, weight=int(cooccurrences),
            jaccard=float(cooccurrences / (n_source + n_target - cooccurrences)),
        )

    eligible_admissions = sum(bool(codes) for codes in diagnoses_per_admission)

    components = sorted(nx.connected_components(graph), key=len, reverse=True)
    largest_component = components[0] if components else set()
    largest_graph = graph.subgraph(largest_component).copy()

    degree = dict(graph.degree())
    strength = dict(graph.degree(weight="weight"))
    betweenness = nx.betweenness_centrality(graph, weight=None, normalized=True)
    metrics = pd.DataFrame({
        "Código": list(graph.nodes()),
        "Grau": [degree[node] for node in graph.nodes()],
        "Força": [strength[node] for node in graph.nodes()],
        "Intermediação": [betweenness[node] for node in graph.nodes()],
    })
    metrics["Descrição"] = metrics["Código"].map(
        lambda code: _describe(dictionary, code, "descricao", "Descrição não disponível")
    )
    metrics["Categoria-pai"] = metrics["Código"].map(
        lambda code: _describe(dictionary, code, "grupo_descricao", "Não disponível")
    )
    metrics["Família clínica"] = metrics["Código"].map(
        lambda code: _describe(dictionary, code, "familia", "Não classificado")
    )
    metrics["Subclasse clínica"] = metrics["Código"].map(
        lambda code: _describe(dictionary, code, "subcategoria", "Não classificado")
    )
    metrics["Classe"] = metrics["Família clínica"].map(CLASS_GROUPS).fillna("Não classificado")

    # Pair-level outputs reproduce the larger notebook's definitions. The
    # expected count assumes independence across the eligible AIHs; the global
    # baseline includes all possible diagnosis pairs, including zero edges.
    code_class = metrics.set_index("Código")["Classe"].to_dict()
    diagnosis_frequency = {
        code: len(admissions) for code, admissions in admissions_by_diagnosis.items()
    }
    frequency_values = list(diagnosis_frequency.values())
    frequency_sum = sum(frequency_values)
    frequency_square_sum = sum(value ** 2 for value in frequency_values)
    observed_global = sum(edge_counts.values())
    expected_global = (
        ((frequency_sum ** 2 - frequency_square_sum) / 2) / eligible_admissions
        if eligible_admissions else 0
    )
    oe_global = observed_global / expected_global if expected_global else 0

    edge_rows = []
    pair_rows = []
    for source, target, attributes in graph.edges(data=True):
        observed = int(attributes["weight"])
        expected = (
            diagnosis_frequency[source] * diagnosis_frequency[target] / eligible_admissions
            if eligible_admissions else 0
        )
        edge_rows.append({
            "Código 1": source,
            "Descrição 1": _describe(dictionary, source, "descricao", "Descrição não disponível"),
            "Código 2": target,
            "Descrição 2": _describe(dictionary, target, "descricao", "Descrição não disponível"),
            "Coocorrências": observed,
            "Jaccard": attributes["jaccard"],
        })
        pair_rows.append({
            "Código 1": source,
            "Descrição 1": _describe(dictionary, source, "descricao", "Descrição não disponível"),
            "Classe 1": code_class.get(source, "Não classificado"),
            "Código 2": target,
            "Descrição 2": _describe(dictionary, target, "descricao", "Descrição não disponível"),
            "Classe 2": code_class.get(target, "Não classificado"),
            "Frequência 1": diagnosis_frequency[source],
            "Frequência 2": diagnosis_frequency[target],
            "Observado": observed,
            "Esperado": expected,
            "O/E": observed / expected if expected else float("nan"),
            "Jaccard": attributes["jaccard"],
        })
    edge_table = pd.DataFrame(edge_rows)
    if not edge_table.empty:
        edge_table = edge_table.sort_values("Coocorrências", ascending=False).reset_index(drop=True)
    pair_oe = pd.DataFrame(pair_rows)
    if not pair_oe.empty:
        pair_oe["O/E relativo ao global"] = pair_oe["O/E"] / oe_global if oe_global else float("nan")
        pair_oe_filtered = (
            pair_oe[pair_oe["Observado"] >= 5]
            .sort_values("O/E", ascending=False)
            .reset_index(drop=True)
        )
    else:
        pair_oe["O/E relativo ao global"] = pd.Series(dtype=float)
        pair_oe_filtered = pair_oe.copy()

    # Aggregate observed and expected totals by class combination. Expected
    # values use every possible pair in each class combination, not only edges.
    class_order = [
        "Comorbidade/fator de risco",
        "Manifestação ou complicação",
        "Infecção/outros",
        "Não classificado",
    ]
    order_index = {name: position for position, name in enumerate(class_order)}

    def class_pair(first: str, second: str) -> tuple[str, str]:
        return tuple(sorted((first, second), key=lambda name: order_index.get(name, 999)))

    class_frequency_sum: Counter[str] = Counter()
    class_frequency_square_sum: Counter[str] = Counter()
    class_node_count: Counter[str] = Counter()
    for code, frequency in diagnosis_frequency.items():
        group = code_class.get(code, "Não classificado")
        class_frequency_sum[group] += frequency
        class_frequency_square_sum[group] += frequency ** 2
        class_node_count[group] += 1

    class_observed: Counter[tuple[str, str]] = Counter()
    class_edge_count: Counter[tuple[str, str]] = Counter()
    for (source, target), weight in edge_counts.items():
        key = class_pair(code_class.get(source, "Não classificado"), code_class.get(target, "Não classificado"))
        class_observed[key] += weight
        class_edge_count[key] += 1

    class_rows = []
    present_classes = [name for name in class_order if class_node_count[name] > 0]
    for index, class_a in enumerate(present_classes):
        for class_b in present_classes[index:]:
            if class_a == class_b:
                possible_pairs = class_node_count[class_a] * (class_node_count[class_a] - 1) // 2
                expected = (
                    (class_frequency_sum[class_a] ** 2 - class_frequency_square_sum[class_a])
                    / 2 / eligible_admissions if eligible_admissions else 0
                )
            else:
                possible_pairs = class_node_count[class_a] * class_node_count[class_b]
                expected = (
                    class_frequency_sum[class_a] * class_frequency_sum[class_b]
                    / eligible_admissions if eligible_admissions else 0
                )
            key = class_pair(class_a, class_b)
            observed = class_observed[key]
            class_rows.append({
                "Par de classes": f"{class_a} × {class_b}",
                "Pares possíveis": possible_pairs,
                "Pares com coocorrência (arestas)": class_edge_count[key],
                "Observado": observed,
                "Esperado": expected,
                "O/E": observed / expected if expected else float("nan"),
            })
    class_oe = pd.DataFrame(class_rows)
    if not class_oe.empty:
        class_oe["O/E relativo ao global"] = class_oe["O/E"] / oe_global if oe_global else float("nan")
        class_oe = class_oe.sort_values("O/E relativo ao global", ascending=False).reset_index(drop=True)
        # Mirror the notebook's global arithmetic consistency checks.
        if int(class_oe["Observado"].sum()) != observed_global:
            raise ArithmeticError("O observado agregado por classe não confere com o total da rede.")
        if not math.isclose(float(class_oe["Esperado"].sum()), expected_global):
            raise ArithmeticError("O esperado agregado por classe não confere com o esperado global.")
        brute_force_expected = sum(
            diagnosis_frequency[first] * diagnosis_frequency[second] / eligible_admissions
            for first, second in combinations(list(graph.nodes()), 2)
        ) if eligible_admissions else 0
        if not math.isclose(brute_force_expected, expected_global):
            raise ArithmeticError("O esperado global não confere com o cálculo par a par.")

    i10_oe = pd.DataFrame()
    if not pair_oe.empty:
        i10_oe = (
            pair_oe[
                ((pair_oe["Código 1"] == "I10") | (pair_oe["Código 2"] == "I10"))
                & (pair_oe["Observado"] >= 5)
            ]
            .sort_values("O/E", ascending=False)
            .reset_index(drop=True)
        )

    degree_distribution = metrics["Grau"].value_counts().sort_index().rename_axis("Grau").reset_index(name="Diagnósticos")
    edge_weight_distribution = (
        edge_table["Coocorrências"].value_counts().sort_index().rename_axis("Coocorrências").reset_index(name="Pares")
        if not edge_table.empty else pd.DataFrame(columns=["Coocorrências", "Pares"])
    )

    by_degree = metrics.sort_values(["Grau", "Força"], ascending=False).reset_index(drop=True)
    by_strength = metrics.sort_values(["Força", "Grau"], ascending=False).reset_index(drop=True)
    by_betweenness = metrics.sort_values("Intermediação", ascending=False).reset_index(drop=True)

    def ranking_by_class(column: str, tie_breaker: str) -> pd.DataFrame:
        sections = []
        for class_name, class_metrics in metrics.groupby("Classe", sort=False):
            ranking = class_metrics.sort_values(
                [column, tie_breaker], ascending=False
            ).head(10).copy()
            ranking.insert(0, "Posição na classe", range(1, len(ranking) + 1))
            sections.append(ranking)
        return pd.concat(sections, ignore_index=True) if sections else pd.DataFrame()

    degree_by_class = ranking_by_class("Grau", "Força")
    strength_by_class = ranking_by_class("Força", "Grau")
    betweenness_by_class = ranking_by_class("Intermediação", "Força")

    if graph.number_of_edges() == 0:
        communities = [{node} for node in graph.nodes()]
        modularity = 0.0
    else:
        communities = nx.community.louvain_communities(
            graph, weight="weight", resolution=1, seed=42
        )
        modularity = nx.community.modularity(graph, communities, weight="weight")
    ordered_communities = sorted(
        communities, key=lambda community: (-len(community), min(community))
    )
    community_by_code = {
        code: number
        for number, community in enumerate(ordered_communities, start=1)
        for code in community
    }
    metrics["Comunidade"] = metrics["Código"].map(community_by_code)
    # The rankings were sorted before community detection, matching the
    # notebook's calculation order. Attach the resulting label for app tables.
    for ranking in (by_degree, by_strength, by_betweenness):
        ranking["Comunidade"] = ranking["Código"].map(community_by_code)

    community_summaries = []
    for number, community in enumerate(ordered_communities, start=1):
        data = metrics[metrics["Código"].isin(community)]
        top = data.sort_values(["Força", "Grau"], ascending=False).head(5)
        community_summaries.append({
            "Comunidade": number,
            "Nós": len(community),
            "Percentual da rede (%)": len(community) / graph.number_of_nodes() * 100
                if graph.number_of_nodes() else 0,
            "Diagnósticos de maior força": "; ".join(
                f"{row['Código']} — {row['Descrição']}" for _, row in top.iterrows()
            ),
            "Famílias clínicas": "; ".join(
                f"{family} ({count})" for family, count in data["Família clínica"].value_counts().items()
            ),
        })
    community_table = pd.DataFrame(community_summaries)

    eligible = eligible_admissions
    i10_admissions = int(df["DIAGNOSTICOS_SECUNDARIOS"].apply(lambda codes: "I10" in codes).sum())
    overall = {
        "Internações selecionadas": len(df),
        "Nós": graph.number_of_nodes(),
        "Arestas": graph.number_of_edges(),
        "Densidade": nx.density(graph),
        "Grau médio": sum(degree.values()) / graph.number_of_nodes() if graph.number_of_nodes() else 0,
        "Nós isolados": nx.number_of_isolates(graph),
        "Componentes conectados": nx.number_connected_components(graph),
        "Nós no maior componente": largest_graph.number_of_nodes(),
        "Arestas no maior componente": largest_graph.number_of_edges(),
        "Número de comunidades Louvain": len(communities),
        "Modularidade Louvain": modularity,
    }
    cleaning_summary = {
        "Internações selecionadas": len(df),
        "Internações com algum diagnóstico secundário preenchido": int(secondary.notna().any(axis=1).sum()),
        "Internações sem nenhum diagnóstico secundário preenchido": int((~secondary.notna().any(axis=1)).sum()),
        "Ocorrências secundárias preenchidas": int(secondary.notna().sum().sum()),
        "Internações com ao menos um CID-10 compatível": int(valid.any(axis=1).sum()),
        "Ocorrências com formato CID-10 compatível": int(valid.sum().sum()),
        "Internações com ao menos um diagnóstico válido na rede": int((valid & ~is_i50).any(axis=1).sum()),
        "Internações sem diagnóstico válido na rede": int((~(valid & ~is_i50).any(axis=1)).sum()),
        "Ocorrências excluídas por formato": int((secondary.notna() & ~valid).sum().sum()),
        "Ocorrências I50 excluídas dos nós": int((valid & is_i50).sum().sum()),
        "Códigos distintos na rede": graph.number_of_nodes(),
    }

    sensitivity = pd.DataFrame()
    if run_sensitivity and graph.number_of_edges():
        rows = []
        for seed in [42] + list(range(19)):
            seed_communities = nx.community.louvain_communities(
                graph, weight="weight", resolution=1, seed=seed
            )
            q = nx.community.modularity(graph, seed_communities, weight="weight", resolution=1)
            sizes = sorted((len(group) for group in seed_communities), reverse=True)
            rows.append({
                "seed": seed,
                "n_communities": len(seed_communities),
                "modularity_Q": q,
                "largest_group": sizes[0],
                "top_six_percentage": sum(sizes[:6]) / graph.number_of_nodes() * 100,
            })
        sensitivity = pd.DataFrame(rows)

    return {
        "cohort": df,
        "graph": graph,
        "largest_graph": largest_graph,
        "metrics": metrics,
        "metrics_by_degree": by_degree,
        "metrics_by_strength": by_strength,
        "metrics_by_betweenness": by_betweenness,
        "degree_by_class": degree_by_class,
        "strength_by_class": strength_by_class,
        "betweenness_by_class": betweenness_by_class,
        "communities": ordered_communities,
        "community_table": community_table,
        "edge_table": edge_table,
        "pair_oe": pair_oe,
        "pair_oe_filtered": pair_oe_filtered,
        "class_oe": class_oe,
        "global_oe": oe_global,
        "expected_global": expected_global,
        "i10_oe": i10_oe,
        "degree_distribution": degree_distribution,
        "edge_weight_distribution": edge_weight_distribution,
        "community_size_distribution": pd.DataFrame({
            "Comunidade": range(1, len(ordered_communities) + 1),
            "Nós": [len(community) for community in ordered_communities],
        }),
        "community_composition": metrics.groupby(
            ["Comunidade", "Família clínica", "Subclasse clínica"], as_index=False
        ).size().rename(columns={"size": "Quantidade"}).sort_values(
            ["Comunidade", "Quantidade"], ascending=[True, False]
        ),
        "diagnosis_frequency": diagnosis_frequency,
        "sensitivity": sensitivity,
        "cleaning_summary": cleaning_summary,
        "overall": overall,
        "eligible_admissions": eligible,
        "i10_admissions": i10_admissions,
        "i10_percentage": i10_admissions / eligible * 100 if eligible else 0,
        "components": components,
        "codes_without_dictionary_match": sorted(set(graph.nodes()) - set(dictionary)),
    }
