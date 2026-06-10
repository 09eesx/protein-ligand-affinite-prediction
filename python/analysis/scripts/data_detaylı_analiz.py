"""
NEO-DOCK — PDBbind Refined Set Biyolojik Analiz Pipeline
=========================================================
Bu pipeline, model tahmin sonuçlarını (test_predictions.csv) ile
metadata (pdbbind_medical_results_top.csv) birleştirerek şu analizleri yapar:

  1. Genel metrikler (Pearson r, RMSE, MAE)
  2. Organizma bazlı hata analizi
  3. Protein bazlı hata analizi (HIV-1, CA2 dominansı testi)
  4. FDA onaylı ilaç (Phase 4) benchmark
  5. Çözünürlük bazlı gürültü analizi
  6. Affinite aralığı bazlı hata (uç değer testi)
  7. Ölçüm tipi bazlı analiz (Kd vs Ki)
  8. Tüm grafiklerin tek PDF'e kaydedilmesi

Kullanım:
    python analysis/scripts/data_detaylı_analiz.py \
        --predictions artifacts/analysis/models/gin_benchmark_best/test_predictions.csv \
        --metadata artifacts/exports/pdbbind_medical_results_top.csv \
        --model-name GIN \
        --output-dir ./analysis_output

    python analysis/scripts/data_detaylı_analiz.py \
        --all-models \
        --models-dir artifacts/analysis/models \
        --metadata artifacts/exports/pdbbind_medical_results_top.csv \
        --output-dir ./analysis_output

Tahmin CSV formatı (benchmark scriptinden gelir):
    pdb, y_true_real, y_pred_real
    veya
    pdb_id, y_true, y_pred
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_pdf import PdfPages

warnings.filterwarnings("ignore")

# ── Stil ─────────────────────────────────────────────────────────────────────
PAPER_BG = "#FFFFFF"
CARD = "#FFFFFF"
BORDER = "#C7CDD6"
TEXT = "#1F2937"
MUTED = "#6B7280"
GRID = "#D9DEE5"
C1, C2, C3, C4 = "#1D4ED8", "#0F766E", "#B45309", "#BE123C"
PALETTE = [C1, C2, C3, C4, "#7C3AED", "#0284C7", "#65A30D", "#C2410C"]

def setup_style():
    plt.rcParams.update({
        "figure.facecolor": PAPER_BG, "axes.facecolor": CARD,
        "savefig.facecolor": PAPER_BG,
        "axes.edgecolor": BORDER, "axes.labelcolor": TEXT,
        "axes.titlecolor": TEXT,
        "xtick.color": TEXT, "ytick.color": TEXT,
        "text.color": TEXT, "grid.color": GRID,
        "grid.alpha": 0.75, "grid.linewidth": 0.8,
        "font.family": "serif",
        "font.size": 11,
        "axes.titlesize": 13, "axes.labelsize": 11,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.labelsize": 10, "ytick.labelsize": 10,
        "legend.frameon": False,
    })


def style_axis(ax, grid_axis="y"):
    ax.set_facecolor(CARD)
    ax.grid(True, axis=grid_axis, linestyle="--", alpha=0.6)
    ax.set_axisbelow(True)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(BORDER)
        ax.spines[side].set_linewidth(0.9)


def safe_pearson(y_true, y_pred):
    x = np.asarray(y_true, dtype=float)
    y = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]

    if len(x) < 2 or np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return 0.0

    return float(np.corrcoef(x, y)[0, 1])


def safe_spearman(y_true, y_pred):
    x = pd.Series(np.asarray(y_true, dtype=float))
    y = pd.Series(np.asarray(y_pred, dtype=float))
    mask = x.notna() & y.notna()
    x = x[mask]
    y = y[mask]

    if len(x) < 2:
        return 0.0

    ranked_x = x.rank(method="average")
    ranked_y = y.rank(method="average")
    corr = ranked_x.corr(ranked_y)
    return 0.0 if pd.isna(corr) else float(corr)

# ── Metrik hesaplama ──────────────────────────────────────────────────────────
def metrics(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mse  = float(np.mean((y_true - y_pred) ** 2))
    rmse = float(np.sqrt(mse))
    mae  = float(np.mean(np.abs(y_true - y_pred)))
    r = safe_pearson(y_true, y_pred)
    sr = safe_spearman(y_true, y_pred)
    return {"n": len(y_true), "mse": mse, "rmse": rmse, "mae": mae,
            "pearson_r": r, "spearman_r": sr}

def fmt(v, decimals=3):
    return f"{v:.{decimals}f}"


def metric_subset(df: pd.DataFrame) -> pd.DataFrame:
    return df.dropna(subset=["y_true", "y_pred"])


def affinity_bin_source(df: pd.DataFrame) -> pd.Series:
    if "y_true_real" in df.columns:
        return pd.to_numeric(df["y_true_real"], errors="coerce")
    return pd.to_numeric(df["y_true"], errors="coerce")


def infer_model_name(pred_path: str) -> str:
    model_dir = Path(pred_path).parent.name
    prefix = model_dir.split("_")[0]
    return prefix.upper()


def discover_prediction_jobs(models_dir: str):
    model_root = Path(models_dir)
    if not model_root.exists():
        raise FileNotFoundError(f"Model klasoru bulunamadi: {models_dir}")

    jobs = []
    for pred_path in sorted(model_root.glob("*/test_predictions.csv")):
        jobs.append({
            "predictions": str(pred_path),
            "model_name": infer_model_name(str(pred_path)),
            "output_subdir": pred_path.parent.name,
        })

    if not jobs:
        raise FileNotFoundError(
            f"{models_dir} altinda hic test_predictions.csv bulunamadi"
        )

    return jobs

# ── Veri yükleme ──────────────────────────────────────────────────────────────
def load_predictions(pred_path: str) -> pd.DataFrame:
    """
    Benchmark scriptinin ürettiği CSV'yi yükler.
    Olası sütun adlarını normalize eder.
    """
    df = pd.read_csv(pred_path)
    # Sütun adlarını normalize et
    rename_map = {}
    for col in df.columns:
        cl = col.lower().strip()
        if cl in {"true_label", "y_true", "actual", "label", "target", "affinity"}:
            rename_map[col] = "y_true"
        elif cl in {"predicted_label", "y_pred", "prediction", "predicted", "pred"}:
            rename_map[col] = "y_pred"
        elif cl in {"pdb_id", "pdb", "id"}:
            rename_map[col] = "pdb_id"
    df = df.rename(columns=rename_map)

    for col in ["y_true_norm", "y_pred_norm", "y_true_real", "y_pred_real", "y_true", "y_pred"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Normalized outputs are the primary analysis surface.
    if "y_true_norm" in df.columns and "y_pred_norm" in df.columns:
        df["y_true"] = df["y_true_norm"]
        df["y_pred"] = df["y_pred_norm"]
    elif "y_true_real" in df.columns and "y_pred_real" in df.columns:
        df["y_true"] = df["y_true_real"]
        df["y_pred"] = df["y_pred_real"]

    required = {"y_true", "y_pred"}
    missing = required - set(df.columns)
    if missing:
        print(f"[UYARI] Sütunlar bulunamadı: {missing}")
        print(f"  Mevcut sütunlar: {list(df.columns)}")
        print("  İlk iki sayısal sütun otomatik atanıyor...")
        num_cols = df.select_dtypes(include=np.number).columns.tolist()
        if len(num_cols) >= 2:
            df["y_true"] = df[num_cols[0]]
            df["y_pred"] = df[num_cols[1]]
        else:
            raise ValueError(f"Tahmin dosyasinda gerekli kolonlar bulunamadi: {pred_path}")

    if "pdb_id" in df.columns:
        df["pdb_id"] = df["pdb_id"].astype(str).str.upper().str.strip()

    df = df.dropna(subset=["y_true", "y_pred"]).copy()
    return df


def load_metadata(meta_path: str) -> pd.DataFrame:
    df = pd.read_csv(meta_path)
    df.columns = [c.strip() for c in df.columns]

    if "pdb_id" in df.columns:
        df["pdb_id"] = df["pdb_id"].astype(str).str.upper().str.strip()

    # Numerikleri dönüştür
    for col in ["resolution", "neg_log_affinity", "mol_weight", "alogp", "max_phase", "year"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Organizma normalize et
    if "organism" in df.columns:
        df["organism_clean"] = df["organism"].str.strip().str.title()
        homo_mask = df["organism_clean"].str.lower().str.contains("homo sapiens", na=False)
        df.loc[homo_mask, "organism_clean"] = "Homo sapiens"

    # Affinite tipi (Ki / Kd)
    if "affinity_raw" in df.columns:
        df["affinity_type"] = df["affinity_raw"].str.extract(r"^(Ki|Kd|IC50|EC50)", expand=False)

    return df


def merge(pred_df: pd.DataFrame, meta_df: pd.DataFrame) -> pd.DataFrame:
    if "pdb_id" not in pred_df.columns:
        print("[UYARI] pred_df'te pdb_id yok, sadece index ile birleştiriliyor.")
        merged = pred_df.copy()
        merged["pdb_id"] = meta_df["pdb_id"].values[:len(merged)] if len(meta_df) >= len(merged) else None
    else:
        merged = pred_df.merge(meta_df, on="pdb_id", how="left")

    merged["abs_error"] = np.abs(merged["y_true"] - merged["y_pred"])
    merged["error"]     = merged["y_pred"] - merged["y_true"]
    return merged


# ── Analiz fonksiyonları ──────────────────────────────────────────────────────

def analyze_overall(df: pd.DataFrame, model_name: str) -> dict:
    m = metrics(df["y_true"], df["y_pred"])
    print(f"\n{'='*55}")
    print(f"  {model_name} — GENEL METRİKLER ({m['n']} örnek)")
    print(f"{'='*55}")
    print(f"  Pearson r   : {fmt(m['pearson_r'])}")
    print(f"  Spearman r  : {fmt(m['spearman_r'])}")
    print(f"  Norm. RMSE  : {fmt(m['rmse'])} z-score")
    print(f"  Norm. MAE   : {fmt(m['mae'])} z-score")
    print(f"  MSE         : {fmt(m['mse'])}")
    print()
    # Deneysel belirsizlik karşılaştırması
    if "y_true_real" in df.columns and "y_pred_real" in df.columns:
        real_m = metrics(df["y_true_real"], df["y_pred_real"])
        exp_uncertainty = 0.5
        print(f"  Referans gerçek-ölçek RMSE : {fmt(real_m['rmse'])} pK")
        print(f"  Referans gerçek-ölçek MAE  : {fmt(real_m['mae'])} pK")
        print(f"  Deneysel belirsizlik sınırı : ~{exp_uncertainty} pK ünitesi")
        if real_m["mae"] <= exp_uncertainty * 1.5:
            print(f"  → Gerçek ölçekte MAE={fmt(real_m['mae'])} — model laboratuvar hassasiyetine yakın ✓")
        else:
            print(f"  → Gerçek ölçekte MAE={fmt(real_m['mae'])} — gelişim alanı mevcut")
    return m


def analyze_organism(df: pd.DataFrame) -> pd.DataFrame:
    if "organism_clean" not in df.columns:
        print("[ATLA] organism sütunu yok")
        return pd.DataFrame()

    result = []
    top_orgs = df["organism_clean"].value_counts().head(10).index.tolist()
    for org in top_orgs:
        sub = metric_subset(df[df["organism_clean"] == org])
        if len(sub) < 5:
            continue
        m = metrics(sub["y_true"], sub["y_pred"])
        result.append({"organism": org, **m})

    if not result:
        print("[ATLA] organizma bazli analiz icin yeterli veri yok")
        return pd.DataFrame()

    rdf = pd.DataFrame(result).sort_values("pearson_r", ascending=False)
    print(f"\n{'─'*55}")
    print("  ORGANİZMA BAZLI ANALİZ")
    print(f"{'─'*55}")
    for _, row in rdf.iterrows():
        print(f"  {row['organism'][:30]:<30}  n={int(row['n']):4d}  "
              f"r={fmt(row['pearson_r'])}  nRMSE={fmt(row['rmse'])}")
    return rdf


def analyze_protein(df: pd.DataFrame, top_n: int = 12) -> pd.DataFrame:
    if "protein_name" not in df.columns:
        print("[ATLA] protein_name sütunu yok")
        return pd.DataFrame()

    result = []
    top_proteins = df["protein_name"].value_counts().head(top_n).index.tolist()
    for prot in top_proteins:
        sub = metric_subset(df[df["protein_name"] == prot])
        if len(sub) < 5:
            continue
        m = metrics(sub["y_true"], sub["y_pred"])
        result.append({"protein": prot, **m})

    if not result:
        print("[ATLA] protein bazli analiz icin yeterli veri yok")
        return pd.DataFrame()

    rdf = pd.DataFrame(result).sort_values("n", ascending=False)
    print(f"\n{'─'*55}")
    print("  PROTEİN BAZLI ANALİZ (veri dominansı testi)")
    print(f"{'─'*55}")
    for _, row in rdf.iterrows():
        flag = " ← dominant" if row["n"] > 50 else ""
        print(f"  {row['protein'][:35]:<35}  n={int(row['n']):4d}  "
              f"r={fmt(row['pearson_r'])}  nRMSE={fmt(row['rmse'])}{flag}")
    return rdf


def analyze_fda(df: pd.DataFrame) -> dict:
    if "max_phase" not in df.columns:
        print("[ATLA] max_phase sütunu yok")
        return {}

    fda  = metric_subset(df[df["max_phase"] == 4.0])
    rest = metric_subset(df[df["max_phase"] != 4.0])
    all_ = metric_subset(df)

    results = {}
    print(f"\n{'─'*55}")
    print("  İLAÇ AŞAMASI BAZLI ANALİZ")
    print(f"{'─'*55}")

    phase_labels = {
        -1.0: "Pre-clinical (-1)", 0.5: "Pre-clinical (0.5)",
         1.0: "Phase 1", 2.0: "Phase 2",
         3.0: "Phase 3", 4.0: "Phase 4 (FDA Onaylı)"
    }
    for phase_val, label in sorted(phase_labels.items()):
        sub = metric_subset(df[df["max_phase"] == phase_val])
        if len(sub) < 5:
            continue
        m = metrics(sub["y_true"], sub["y_pred"])
        results[label] = m
        print(f"  {label:<25}  n={m['n']:4d}  r={fmt(m['pearson_r'])}  nRMSE={fmt(m['rmse'])}")

    if len(fda) > 5 and len(all_) > 5:
        m_fda = metrics(fda["y_true"], fda["y_pred"])
        m_all = metrics(all_["y_true"], all_["y_pred"])
        delta_rmse = m_all["rmse"] - m_fda["rmse"]
        print(f"\n  Genel nRMSE    : {fmt(m_all['rmse'])}")
        print(f"  FDA-only nRMSE : {fmt(m_fda['rmse'])}")
        if delta_rmse > 0:
            print(f"  → FDA onaylı ilaçlarda nRMSE {fmt(delta_rmse)} daha düşük ✓")
        else:
            print(f"  → FDA onaylı ilaçlarda fark: {fmt(delta_rmse)}")

    return results


def analyze_resolution(df: pd.DataFrame) -> pd.DataFrame:
    if "resolution" not in df.columns:
        print("[ATLA] resolution sütunu yok")
        return pd.DataFrame()

    bins   = [0, 1.2, 1.5, 1.8, 2.0, 2.2, 2.5, 99]
    labels = ["<1.2Å", "1.2–1.5", "1.5–1.8", "1.8–2.0", "2.0–2.2", "2.2–2.5", ">2.5"]
    df = df.copy()
    df["res_bin"] = pd.cut(df["resolution"], bins=bins, labels=labels)

    result = []
    print(f"\n{'─'*55}")
    print("  ÇÖZÜNÜRLÜK BAZLI ANALİZ (gürültü etkisi)")
    print(f"{'─'*55}")
    for label in labels:
        sub = metric_subset(df[df["res_bin"] == label])
        if len(sub) < 5:
            continue
        m = metrics(sub["y_true"], sub["y_pred"])
        result.append({"resolution_bin": label, **m})
        print(f"  {label:<10}  n={m['n']:4d}  r={fmt(m['pearson_r'])}  nRMSE={fmt(m['rmse'])}")

    if not result:
        print("[ATLA] cozunurluk bazli analiz icin yeterli veri yok")
        return pd.DataFrame()

    return pd.DataFrame(result)


def analyze_affinity_range(df: pd.DataFrame) -> pd.DataFrame:
    bins   = [0, 4, 6, 8, 10, 99]
    labels = ["2–4 (Zayıf)", "4–6 (Orta-)", "6–8 (Güçlü)", "8–10 (Çok Güçlü)", ">10 (Ultra)"]
    df = df.copy()
    df["aff_bin"] = pd.cut(affinity_bin_source(df), bins=bins, labels=labels)

    result = []
    print(f"\n{'─'*55}")
    print("  AFİNİTE ARALIĞI BAZLI ANALİZ (uç değer testi)")
    print(f"{'─'*55}")
    for label in labels:
        sub = metric_subset(df[df["aff_bin"] == label])
        if len(sub) < 5:
            continue
        m = metrics(sub["y_true"], sub["y_pred"])
        result.append({"affinity_range": label, **m})
        bias = sub["error"].mean()
        direction = "yukarı tahmin" if bias > 0.1 else "aşağı tahmin" if bias < -0.1 else "dengeli"
        print(f"  {label:<22}  n={m['n']:4d}  r={fmt(m['pearson_r'])}  "
              f"nRMSE={fmt(m['rmse'])}  bias={fmt(bias)} ({direction})")

    if not result:
        print("[ATLA] affinite araligi analizi icin yeterli veri yok")
        return pd.DataFrame()

    return pd.DataFrame(result)


def analyze_affinity_type(df: pd.DataFrame) -> pd.DataFrame:
    if "affinity_type" not in df.columns:
        print("[ATLA] affinity_type sütunu yok")
        return pd.DataFrame()

    result = []
    print(f"\n{'─'*55}")
    print("  ÖLÇÜM TİPİ BAZLI ANALİZ (Kd vs Ki)")
    print(f"{'─'*55}")
    for atype in ["Ki", "Kd", "IC50", "EC50"]:
        sub = metric_subset(df[df["affinity_type"] == atype])
        if len(sub) < 5:
            continue
        m = metrics(sub["y_true"], sub["y_pred"])
        result.append({"type": atype, **m})
        print(f"  {atype:<6}  n={m['n']:4d}  r={fmt(m['pearson_r'])}  nRMSE={fmt(m['rmse'])}")

    if not result:
        print("[ATLA] olcum tipi analizi icin yeterli veri yok")
        return pd.DataFrame()

    return pd.DataFrame(result)


# ── Grafik fonksiyonları ──────────────────────────────────────────────────────

def plot_scatter(ax, df, model_name, overall_m):
    ax.scatter(df["y_true"], df["y_pred"], alpha=0.25, s=8, color=C1, edgecolors="none")
    lims = [min(df["y_true"].min(), df["y_pred"].min()) - 0.3,
            max(df["y_true"].max(), df["y_pred"].max()) + 0.3]
    ax.plot(lims, lims, "--", color=C4, linewidth=1.5, label="İdeal")
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel("Gerçek Affinite (normalize z-score)")
    ax.set_ylabel("Tahmin Edilen Affinite (normalize z-score)")
    ax.set_title(f"{model_name} Tahmin-Uygunluk Grafiği\nr={fmt(overall_m['pearson_r'])}  "
                 f"nRMSE={fmt(overall_m['rmse'])}  n={overall_m['n']}")
    ax.legend(fontsize=9)
    style_axis(ax)


def plot_residuals(ax, df):
    ax.scatter(df["y_true"], df["error"], alpha=0.25, s=8, color=C2, edgecolors="none")
    ax.axhline(0, color=C4, linewidth=1.5, linestyle="--")
    ax.axhline(0.5, color=MUTED, linewidth=1, linestyle=":", alpha=0.7)
    ax.axhline(-0.5, color=MUTED, linewidth=1, linestyle=":", alpha=0.7)
    ax.set_xlabel("Gerçek Affinite (normalize z-score)")
    ax.set_ylabel("Residual (normalize tahmin − normalize gerçek)")
    ax.set_title("Residual Dağılımı\n(noktalı çizgiler = normalize hata referansı)")
    style_axis(ax)


def plot_error_hist(ax, df, overall_m):
    ax.hist(df["abs_error"], bins=50, color=C3, edgecolor=PAPER_BG, linewidth=0.6, alpha=0.88)
    ax.axvline(overall_m["mae"], color=C1, linewidth=2, linestyle="--",
               label=f"nMAE={fmt(overall_m['mae'])}")
    ax.axvline(0.5, color=C4, linewidth=1.5, linestyle=":", label="Referans eşik (0.5 z)")
    ax.set_xlabel("Mutlak Hata (normalize z-score)")
    ax.set_ylabel("Frekans")
    ax.set_title("Hata Dağılımı")
    ax.legend(fontsize=9)
    style_axis(ax)


def plot_organism_bar(ax, org_df):
    if org_df.empty:
        ax.text(0.5, 0.5, "Veri yok", ha="center", va="center", transform=ax.transAxes)
        return
    top = org_df.head(8)
    bars = ax.barh(top["organism"], top["pearson_r"],
                   color=[PALETTE[i % len(PALETTE)] for i in range(len(top))],
                   edgecolor=PAPER_BG, linewidth=0.8)
    ax.set_xlabel("Pearson r")
    ax.set_title("Organizma Bazlı Pearson r")
    ax.axvline(0.6, color=MUTED, linewidth=1, linestyle=":", alpha=0.7)
    for bar, row in zip(bars, top.itertuples()):
        ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2,
                f"n={int(row.n)}", va="center", fontsize=8, color=MUTED)
    style_axis(ax, grid_axis="x")


def plot_protein_bar(ax, prot_df):
    if prot_df.empty:
        ax.text(0.5, 0.5, "Veri yok", ha="center", va="center", transform=ax.transAxes)
        return
    top = prot_df.head(10)
    colors = [C4 if n > 50 else C2 for n in top["n"]]
    bars = ax.barh(top["protein"].str[:30], top["rmse"],
                   color=colors, edgecolor=PAPER_BG, linewidth=0.8)
    ax.set_xlabel("nRMSE")
    ax.set_title("Protein Bazlı nRMSE\n(kırmızı = baskın protein, n > 50)")
    for bar, row in zip(bars, top.itertuples()):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                f"n={int(row.n)}", va="center", fontsize=8, color=MUTED)
    style_axis(ax, grid_axis="x")


def plot_fda_comparison(ax, df):
    if "max_phase" not in df.columns:
        ax.text(0.5, 0.5, "Veri yok", ha="center", va="center", transform=ax.transAxes)
        return
    phase_map = {-1.0: "Pre(-1)", 0.5: "Pre(0.5)", 1.0: "Ph.1",
                 2.0: "Ph.2", 3.0: "Ph.3", 4.0: "Ph.4 (FDA)"}
    data = []
    for pv, label in sorted(phase_map.items()):
        sub = metric_subset(df[df["max_phase"] == pv])
        if len(sub) < 5:
            continue
        m = metrics(sub["y_true"], sub["y_pred"])
        data.append({"label": label, "rmse": m["rmse"], "r": m["pearson_r"], "n": m["n"]})
    if not data:
        return
    ddf = pd.DataFrame(data)
    colors = [C1 if "FDA" in l else C2 for l in ddf["label"]]
    bars = ax.bar(ddf["label"], ddf["rmse"], color=colors, edgecolor=PAPER_BG, linewidth=0.8)
    ax.set_ylabel("nRMSE")
    ax.set_title("İlaç Aşamasına Göre nRMSE\n(yeşil = FDA onaylı)")
    ax.tick_params(axis='x', rotation=30)
    for bar, row in zip(bars, ddf.itertuples()):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"n={int(row.n)}", ha="center", fontsize=8, color=MUTED)
    style_axis(ax)


def plot_resolution_line(ax, res_df):
    if res_df.empty:
        ax.text(0.5, 0.5, "Veri yok", ha="center", va="center", transform=ax.transAxes)
        return
    ax2 = ax.twinx()
    ax.plot(res_df["resolution_bin"], res_df["rmse"], "o-", color=C4, linewidth=2, label="nRMSE")
    ax2.plot(res_df["resolution_bin"], res_df["pearson_r"], "s--", color=C1, linewidth=2, label="Pearson r")
    ax.set_xlabel("Çözünürlük Aralığı (Å)")
    ax.set_ylabel("nRMSE", color=C4)
    ax2.set_ylabel("Pearson r", color=C1)
    ax.set_title("Çözünürlük Bazlı Model Performansı\n(gürültü teorisi testi)")
    ax.tick_params(axis='x', rotation=30)
    ax2.spines["right"].set_color(BORDER)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=9)
    style_axis(ax)


def plot_affinity_range(ax, aff_df):
    if aff_df.empty:
        ax.text(0.5, 0.5, "Veri yok", ha="center", va="center", transform=ax.transAxes)
        return
    colors = [PALETTE[i % len(PALETTE)] for i in range(len(aff_df))]
    bars = ax.bar(aff_df["affinity_range"], aff_df["rmse"],
                  color=colors, edgecolor=PAPER_BG, linewidth=0.8)
    ax.set_ylabel("nRMSE")
    ax.set_title("Affinite Aralığına Göre nRMSE\n(uç değer testi)")
    ax.tick_params(axis='x', rotation=25)
    for bar, row in zip(bars, aff_df.itertuples()):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"n={int(row.n)}", ha="center", fontsize=8, color=MUTED)
    style_axis(ax)


def plot_kd_ki(ax, type_df, df):
    if type_df.empty or "affinity_type" not in df.columns:
        ax.text(0.5, 0.5, "Veri yok", ha="center", va="center", transform=ax.transAxes)
        return
    for i, atype in enumerate(["Ki", "Kd"]):
        sub = metric_subset(df[df["affinity_type"] == atype])
        if len(sub) < 5:
            continue
        ax.scatter(sub["y_true"], sub["y_pred"],
                   alpha=0.2, s=6, color=PALETTE[i], label=atype, edgecolors="none")
    lims = [df["y_true"].min() - 0.3, df["y_true"].max() + 0.3]
    ax.plot(lims, lims, "--", color=C4, linewidth=1.5)
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel("Gerçek Affinite (normalize z-score)")
    ax.set_ylabel("Tahmin Edilen (normalize z-score)")
    ax.set_title("Kd vs Ki Scatter\n(kimyasal gürültü karşılaştırması)")
    ax.legend(fontsize=9)
    style_axis(ax)


# ── Rapor kaydet ──────────────────────────────────────────────────────────────

def save_report(df, overall_m, org_df, prot_df, res_df, aff_df, type_df,
                output_dir: str, model_name: str):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    setup_style()
    pdf_path = out / f"{model_name.lower()}_full_analysis.pdf"

    with PdfPages(pdf_path) as pdf:
        # ── Sayfa 1: Genel bakış ──
        fig = plt.figure(figsize=(18, 12), facecolor=PAPER_BG)
        fig.suptitle(f"NEO-DOCK | {model_name} Model Analiz Raporu",
                     fontsize=16, color=TEXT, y=0.98, fontweight="bold")
        gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

        plot_scatter(fig.add_subplot(gs[0, 0]), df, model_name, overall_m)
        plot_residuals(fig.add_subplot(gs[0, 1]), df)
        plot_error_hist(fig.add_subplot(gs[0, 2]), df, overall_m)
        plot_organism_bar(fig.add_subplot(gs[1, 0]), org_df)
        plot_protein_bar(fig.add_subplot(gs[1, 1]), prot_df)
        plot_fda_comparison(fig.add_subplot(gs[1, 2]), df)

        pdf.savefig(fig, facecolor=PAPER_BG, bbox_inches="tight")
        plt.close(fig)

        # ── Sayfa 2: Derinlemesine analizler ──
        fig2 = plt.figure(figsize=(18, 8), facecolor=PAPER_BG)
        fig2.suptitle(f"{model_name} — Biyolojik Kırılım Analizleri",
                  fontsize=14, color=TEXT, y=0.98, fontweight="bold")
        gs2 = gridspec.GridSpec(1, 3, figure=fig2, hspace=0.4, wspace=0.35)

        plot_resolution_line(fig2.add_subplot(gs2[0, 0]), res_df)
        plot_affinity_range(fig2.add_subplot(gs2[0, 1]), aff_df)
        plot_kd_ki(fig2.add_subplot(gs2[0, 2]), type_df, df)

        pdf.savefig(fig2, facecolor=PAPER_BG, bbox_inches="tight")
        plt.close(fig2)

    print(f"\n✓ PDF raporu kaydedildi: {pdf_path}")

    # ── PNG'leri de ayrıca kaydet ──
    setup_style()
    for plot_fn, fname, figsize in [
        (lambda ax: plot_scatter(ax, df, model_name, overall_m),   "scatter.png",     (7, 6)),
        (lambda ax: plot_residuals(ax, df),                          "residuals.png",   (7, 6)),
        (lambda ax: plot_error_hist(ax, df, overall_m),              "error_hist.png",  (7, 5)),
        (lambda ax: plot_organism_bar(ax, org_df),                   "organism.png",    (8, 5)),
        (lambda ax: plot_protein_bar(ax, prot_df),                   "proteins.png",    (9, 5)),
        (lambda ax: plot_fda_comparison(ax, df),                     "fda_phases.png",  (7, 5)),
        (lambda ax: plot_resolution_line(ax, res_df),                "resolution.png",  (7, 5)),
        (lambda ax: plot_affinity_range(ax, aff_df),                 "aff_range.png",   (7, 5)),
        (lambda ax: plot_kd_ki(ax, type_df, df),                     "kd_ki.png",       (7, 6)),
    ]:
        fig, ax = plt.subplots(figsize=figsize, facecolor=PAPER_BG)
        plot_fn(ax)
        fig.tight_layout()
        fig.savefig(out / fname, facecolor=PAPER_BG, dpi=300, bbox_inches="tight")
        plt.close(fig)

    print(f"✓ PNG grafikler kaydedildi: {out}/")

    # ── CSV özet ──
    summary_rows = [
        {"analiz": "Genel", "segment": "Tümü",
         "n": overall_m["n"],
         "mse": fmt(overall_m["mse"]),
         "scale": "normalized",
         "pearson_r": fmt(overall_m["pearson_r"]),
         "spearman_r": fmt(overall_m["spearman_r"]),
         "rmse": fmt(overall_m["rmse"]), "mae": fmt(overall_m["mae"])},
    ]
    for df_part, key in [(org_df, "organism"), (prot_df, "protein"),
                         (res_df, "resolution_bin"), (aff_df, "affinity_range")]:
        if df_part is not None and not df_part.empty:
            col = key
            for _, row in df_part.iterrows():
                summary_rows.append({
                    "analiz": key, "segment": row[col],
                    "n": int(row["n"]),
                    "mse": fmt(row["mse"]),
                    "scale": "normalized",
                    "pearson_r": fmt(row["pearson_r"]),
                    "spearman_r": fmt(row["spearman_r"]),
                    "rmse": fmt(row["rmse"]), "mae": fmt(row["mae"]),
                })

    csv_path = out / f"{model_name.lower()}_analysis_summary.csv"
    pd.DataFrame(summary_rows).to_csv(csv_path, index=False)
    print(f"✓ Özet CSV kaydedildi: {csv_path}")

    return pdf_path


def save_all_models_summary(rows: list[dict], output_dir: str) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    table = pd.DataFrame(rows)
    table = table.sort_values(["pearson_r", "rmse"], ascending=[False, True]).reset_index(drop=True)

    csv_path = out / "all_models_overall_metrics.csv"
    table.to_csv(csv_path, index=False)
    print(f"✓ Tüm modeller genel metrik tablosu kaydedildi: {csv_path}")
    return csv_path


# ── Ana fonksiyon ─────────────────────────────────────────────────────────────

def run(pred_path: str, meta_path: str, model_name: str, output_dir: str):
    print(f"\nYükleniyor...")
    pred_df = load_predictions(pred_path)
    meta_df = load_metadata(meta_path)
    df      = merge(pred_df, meta_df)

    print(f"  Tahmin: {len(pred_df)} satır")
    print(f"  Metadata: {len(meta_df)} satır")
    print(f"  Birleştirilmiş: {len(df)} satır")
    if "y_true_norm" in pred_df.columns and "y_pred_norm" in pred_df.columns:
        print("  Analiz ölçeği: normalize edilmiş label'lar (z-score)")
    elif "y_true_real" in pred_df.columns and "y_pred_real" in pred_df.columns:
        print("  Analiz ölçeği: gerçek label'lar (fallback)")
    matched = df["organism"].notna().sum() if "organism" in df.columns else 0
    print(f"  Metadata eşleşmesi: {matched}/{len(df)}")

    overall_m = analyze_overall(df, model_name)
    org_df    = analyze_organism(df)
    prot_df   = analyze_protein(df)
    _         = analyze_fda(df)
    res_df    = analyze_resolution(df)
    aff_df    = analyze_affinity_range(df)
    type_df   = analyze_affinity_type(df)

    save_report(df, overall_m, org_df, prot_df, res_df, aff_df, type_df,
                output_dir, model_name)

    print(f"\n{'='*55}")
    print("  ANALİZ TAMAMLANDI")
    print(f"  Çıktılar: {output_dir}/")
    print(f"{'='*55}\n")

    return {
        "model_name": model_name,
        "predictions": pred_path,
        "output_dir": output_dir,
        "n": int(overall_m["n"]),
        "mse": float(overall_m["mse"]),
        "rmse": float(overall_m["rmse"]),
        "mae": float(overall_m["mae"]),
        "pearson_r": float(overall_m["pearson_r"]),
        "spearman_r": float(overall_m["spearman_r"]),
    }


def run_all(models_dir: str, meta_path: str, output_dir: str):
    jobs = discover_prediction_jobs(models_dir)
    print(f"\nToplam {len(jobs)} model bulundu: {models_dir}")
    all_rows = []

    for index, job in enumerate(jobs, start=1):
        model_output_dir = str(Path(output_dir) / job["output_subdir"])
        print(f"\n{'#'*70}")
        print(
            f"[{index}/{len(jobs)}] {job['model_name']} analiz ediliyor: "
            f"{job['predictions']}"
        )
        print(f"{'#'*70}")
        row = run(job["predictions"], meta_path, job["model_name"], model_output_dir)
        row["output_subdir"] = job["output_subdir"]
        all_rows.append(row)

    save_all_models_summary(all_rows, output_dir)


def main():
    parser = argparse.ArgumentParser(description="NEO-DOCK Biyolojik Analiz Pipeline")
    parser.add_argument("--predictions",
                        help="Tahmin CSV dosyası (benchmark scriptinden)")
    parser.add_argument("--metadata",    required=True,
                        help="pdbbind_medical_results.csv")
    parser.add_argument("--model-name",  default="GIN",
                        help="Model adı (grafik başlıklarında görünür)")
    parser.add_argument("--output-dir",  default="./analysis_output",
                        help="Çıktı klasörü")
    parser.add_argument("--all-models", action="store_true",
                        help="artifacts/analysis/models altindaki tum test_predictions.csv dosyalarini calistir")
    parser.add_argument("--models-dir", default="artifacts/analysis/models",
                        help="Coklu calistirma icin model klasoru")
    args = parser.parse_args()

    if not Path(args.metadata).exists():
        print(f"HATA: {args.metadata} bulunamadı")
        return

    if args.all_models:
        try:
            run_all(args.models_dir, args.metadata, args.output_dir)
        except FileNotFoundError as exc:
            print(f"HATA: {exc}")
        return

    if not args.predictions:
        print("HATA: Tek model calistirmasi icin --predictions gerekli")
        return

    if not Path(args.predictions).exists():
        print(f"HATA: {args.predictions} bulunamadı")
        return

    run(args.predictions, args.metadata, args.model_name, args.output_dir)


if __name__ == "__main__":
    main()
