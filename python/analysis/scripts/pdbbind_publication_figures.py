from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages


FIG_DPI = 300
TEXT_COLOR = "#1f2937"
MUTED = "#6b7280"
GRID = "#d1d5db"
ACCENT = "#1d4ed8"
ACCENT_2 = "#0f766e"
ACCENT_3 = "#b45309"
ACCENT_4 = "#7c3aed"
ACCENT_5 = "#be123c"
BAR_COLORS = [
    "#1d4ed8",
    "#2563eb",
    "#0284c7",
    "#0f766e",
    "#65a30d",
    "#ca8a04",
    "#c2410c",
    "#be123c",
    "#7c3aed",
    "#4338ca",
]

PHASE_META = [
    {"key": "0", "label": "Presubmission", "color": "#94a3b8"},
    {"key": "1", "label": "Phase 1", "color": "#3b82f6"},
    {"key": "2", "label": "Phase 2", "color": "#10b981"},
    {"key": "3", "label": "Phase 3", "color": "#f59e0b"},
    {"key": "4", "label": "Approved", "color": "#ef4444"},
]



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate publication-style PDBbind metadata figures from CSV."
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("artifacts/exports/pdbbind_medical_results_top.csv"),
        help="CSV metadata file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/analysis/output/publication_figures"),
        help="Directory to write PNG and PDF outputs.",
    )
    return parser.parse_args()


def setup_publication_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#9ca3af",
            "axes.labelcolor": TEXT_COLOR,
            "axes.titlecolor": TEXT_COLOR,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": TEXT_COLOR,
            "ytick.color": TEXT_COLOR,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "grid.alpha": 0.7,
            "font.family": "serif",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
        }
    )


def clean_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and np.isnan(value):
        return ""
    return str(value).strip()


def normalize_organism(value: object) -> str:
    text = clean_text(value)
    lowered = text.lower()
    if not text:
        return "Unknown"
    if lowered in {"homo sapiens", "human"}:
        return "Homo sapiens"
    if "human immunodeficiency virus 1" in lowered:
        return "HIV-1"
    if lowered == "escherichia coli":
        return "E. coli"
    if lowered == "mycobacterium tuberculosis":
        return "M. tuberculosis"
    return text.title()


def load_metadata(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {path}")

    df = pd.read_csv(path)
    df.columns = [column.strip() for column in df.columns]

    for column in [
        "resolution",
        "resolution_rcsb",
        "year",
        "neg_log_affinity",
        "max_phase",
        "mol_weight",
        "alogp",
    ]:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    if "organism" in df.columns:
        df["organism_clean"] = df["organism"].map(normalize_organism)

    if "protein_name" in df.columns:
        df["protein_name_clean"] = (
            df["protein_name"].fillna("").astype(str).str.strip().str.upper()
        )

    resolution = df.get("resolution")
    if resolution is not None and "resolution_rcsb" in df.columns:
        df["resolution_final"] = resolution.fillna(df["resolution_rcsb"])
    elif resolution is not None:
        df["resolution_final"] = resolution
    else:
        df["resolution_final"] = df.get("resolution_rcsb")

    return df


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.12,
        1.05,
        label,
        transform=ax.transAxes,
        fontsize=14,
        fontweight="bold",
        color=TEXT_COLOR,
        va="bottom",
    )


def finalize_axis(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.grid(True, axis=grid_axis, linestyle="--")
    ax.set_axisbelow(True)


def save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> tuple[Path, Path]:
    png_path = output_dir / f"{stem}.png"
    pdf_path = output_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=FIG_DPI, bbox_inches="tight")
    fig.savefig(pdf_path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def figure_dataset_overview(df: pd.DataFrame) -> plt.Figure:
    total = len(df)
    affinity = df["neg_log_affinity"].dropna()
    resolution = df["resolution_final"].dropna()
    years = df["year"].dropna()
    fda = (df["max_phase"] == 4).sum() if "max_phase" in df.columns else 0
    human = (df["organism_clean"] == "Homo sapiens").sum() if "organism_clean" in df.columns else 0

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    cards = [
        (axes[0], f"{total:,}", "Total complexes", ACCENT),
        (axes[1], f"{affinity.mean():.2f}", "Mean pK affinity", ACCENT_2),
        (axes[2], f"{resolution.mean():.2f} A", "Mean resolution", ACCENT_3),
    ]

    for index, (ax, value, label, color) in enumerate(cards):
        ax.axis("off")
        ax.text(0.03, 0.78, value, fontsize=26, fontweight="bold", color=color, transform=ax.transAxes)
        ax.text(0.03, 0.46, label, fontsize=12, color=TEXT_COLOR, transform=ax.transAxes)
        if index == 0:
            note = f"Human: {human:,} | FDA-approved: {fda:,}"
        elif index == 1:
            note = f"SD = {affinity.std():.2f} | Range = {affinity.min():.2f} to {affinity.max():.2f}"
        else:
            note = f"Years covered: {int(years.min())}-{int(years.max())}" if len(years) else "Year unavailable"
        ax.text(0.03, 0.20, note, fontsize=10, color=MUTED, transform=ax.transAxes)
        ax.add_patch(
            plt.Rectangle((0.0, 0.0), 1.0, 1.0, transform=ax.transAxes, fill=False, linewidth=1.0, edgecolor="#d1d5db")
        )

    fig.suptitle("Figure 1. PDBbind metadata overview", x=0.02, y=1.04, ha="left", fontsize=15, fontweight="bold")
    fig.tight_layout()
    return fig


def figure_records_by_year(df: pd.DataFrame) -> plt.Figure:
    year_counts = (
        df["year"].dropna().astype(int).value_counts().sort_index().rename_axis("year").reset_index(name="count")
    )
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    ax.plot(year_counts["year"], year_counts["count"], color=ACCENT, linewidth=2.2)
    ax.fill_between(year_counts["year"], year_counts["count"], color=ACCENT, alpha=0.14)
    ax.set_title("Figure 2. Dataset growth over time", loc="left", pad=12, fontweight="bold")
    ax.set_xlabel("Deposition year")
    ax.set_ylabel("Complex count")
    finalize_axis(ax)
    return fig


def figure_top_organisms(df: pd.DataFrame, top_n: int = 8) -> plt.Figure:
    counts = df["organism_clean"].value_counts().head(top_n).sort_values()
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    bars = ax.barh(counts.index, counts.values, color=BAR_COLORS[: len(counts)], edgecolor="white")
    ax.set_title("Figure 3. Top source organisms", loc="left", pad=12, fontweight="bold")
    ax.set_xlabel("Complex count")
    finalize_axis(ax, grid_axis="x")
    for bar, value in zip(bars, counts.values):
        ax.text(value + max(counts.values) * 0.01, bar.get_y() + bar.get_height() / 2, f"{value:,}", va="center", fontsize=10)
    return fig


def figure_top_proteins(df: pd.DataFrame, top_n: int = 10) -> plt.Figure:
    counts = df["protein_name_clean"].value_counts().head(top_n).sort_values()
    labels = [label[:42] + "..." if len(label) > 42 else label for label in counts.index]
    fig, ax = plt.subplots(figsize=(9.4, 5.6))
    bars = ax.barh(labels, counts.values, color=BAR_COLORS[: len(counts)], edgecolor="white")
    ax.set_title("Figure 4. Most represented proteins", loc="left", pad=12, fontweight="bold")
    ax.set_xlabel("Complex count")
    finalize_axis(ax, grid_axis="x")
    for bar, value in zip(bars, counts.values):
        ax.text(value + max(counts.values) * 0.01, bar.get_y() + bar.get_height() / 2, f"{value:,}", va="center", fontsize=10)
    return fig


def figure_affinity_distribution(df: pd.DataFrame) -> plt.Figure:
    affinity = df["neg_log_affinity"].dropna()
    bins = np.arange(2.0, max(12.5, affinity.max() + 0.5), 1.0)
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    ax.hist(affinity, bins=bins, color=ACCENT_2, edgecolor="white", linewidth=0.8)
    ax.axvline(affinity.mean(), color=ACCENT_5, linestyle="--", linewidth=1.8, label=f"Mean = {affinity.mean():.2f}")
    ax.set_title("Figure 5. Binding affinity distribution", loc="left", pad=12, fontweight="bold")
    ax.set_xlabel("Negative log affinity (pK)")
    ax.set_ylabel("Complex count")
    ax.legend(frameon=False)
    finalize_axis(ax)
    return fig


def figure_resolution_distribution(df: pd.DataFrame) -> plt.Figure:
    resolution = df["resolution_final"].dropna()
    bins = np.arange(0.6, max(3.2, resolution.max() + 0.2), 0.2)
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    ax.hist(resolution, bins=bins, color=ACCENT_3, edgecolor="white", linewidth=0.8)
    ax.axvline(resolution.mean(), color=ACCENT_5, linestyle="--", linewidth=1.8, label=f"Mean = {resolution.mean():.2f} A")
    ax.set_title("Figure 6. Structure resolution distribution", loc="left", pad=12, fontweight="bold")
    ax.set_xlabel("Resolution (A)")
    ax.set_ylabel("Complex count")
    ax.legend(frameon=False)
    finalize_axis(ax)
    return fig


def figure_phase_distribution(df: pd.DataFrame) -> plt.Figure:
    phase = df["max_phase"].dropna()
    counts = phase.value_counts().sort_index()
    labels = []
    values = []
    colors = []
    phase_map = {item["key"]: item for item in PHASE_META}
    for key, value in counts.items():
        lookup = phase_map.get(str(float(key)).rstrip("0").rstrip("."), phase_map.get(str(key)))
        if lookup is None:
            lookup = {"label": f"Phase {key}", "color": ACCENT_4}
        labels.append(lookup["label"])
        values.append(value)
        colors.append(lookup["color"])

    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    bars = ax.barh(labels, values, color=colors, edgecolor="white")
    ax.set_title("Figure 7. Ligand development phase coverage", loc="left", pad=12, fontweight="bold")
    ax.set_xlabel("Ligand count")
    finalize_axis(ax, grid_axis="x")
    for bar, value in zip(bars, values):
        ax.text(value + max(values) * 0.01, bar.get_y() + bar.get_height() / 2, f"{value:,}", va="center", fontsize=10)
    return fig


def figure_field_completeness(df: pd.DataFrame) -> plt.Figure:
    fields = [
        "pdb_id",
        "protein_name",
        "organism",
        "smiles",
        "chembl_id",
        "mol_weight",
        "alogp",
        "drug_name",
        "max_phase",
        "gene",
        "top_diseases",
    ]
    completeness = []
    for field in fields:
        filled = df[field].notna().sum() if field in df.columns else 0
        completeness.append((field, 100.0 * filled / len(df)))

    completeness_df = pd.DataFrame(completeness, columns=["field", "percent"]).sort_values("percent")
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    bars = ax.barh(completeness_df["field"], completeness_df["percent"], color=ACCENT_4, edgecolor="white")
    ax.set_title("Figure 8. Metadata completeness", loc="left", pad=12, fontweight="bold")
    ax.set_xlabel("Filled entries (%)")
    ax.set_xlim(0, 100)
    finalize_axis(ax, grid_axis="x")
    for bar, value in zip(bars, completeness_df["percent"]):
        ax.text(value + 1.0, bar.get_y() + bar.get_height() / 2, f"{value:.1f}%", va="center", fontsize=10)
    return fig


def generate_figures(df: pd.DataFrame) -> list[tuple[str, plt.Figure]]:
    return [
        ("fig01_dataset_overview", figure_dataset_overview(df)),
        ("fig02_records_by_year", figure_records_by_year(df)),
        ("fig03_top_organisms", figure_top_organisms(df)),
        ("fig04_top_proteins", figure_top_proteins(df)),
        ("fig05_affinity_distribution", figure_affinity_distribution(df)),
        ("fig06_resolution_distribution", figure_resolution_distribution(df)),
        ("fig07_phase_distribution", figure_phase_distribution(df)),
        ("fig08_field_completeness", figure_field_completeness(df)),
    ]


def save_combined_pdf(df: pd.DataFrame, output_dir: Path) -> Path:
    pdf_path = output_dir / "pdbbind_publication_figures.pdf"
    with PdfPages(pdf_path) as pdf:
        for _, fig in generate_figures(df):
            pdf.savefig(fig, dpi=FIG_DPI, bbox_inches="tight")
            plt.close(fig)
    return pdf_path


def main() -> None:
    args = parse_args()
    setup_publication_style()
    df = load_metadata(args.metadata)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: list[Path] = []
    for stem, fig in generate_figures(df):
        png_path, pdf_path = save_figure(fig, args.output_dir, stem)
        saved_paths.extend([png_path, pdf_path])

    combined_pdf = save_combined_pdf(df, args.output_dir)
    saved_paths.append(combined_pdf)

    print(f"Generated {len(saved_paths)} files in {args.output_dir}")
    for path in saved_paths:
        print(f" - {path}")


if __name__ == "__main__":
    main()
