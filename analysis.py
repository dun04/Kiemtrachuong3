from __future__ import annotations

from io import StringIO
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "students_cleaned_final.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.dpi": 130,
        "font.size": 10,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "legend.fontsize": 9,
    }
)


def ensure_output_dir() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)


def load_data() -> pd.DataFrame:
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Khong tim thay file du lieu: {DATA_FILE}. Hay dat students_cleaned_final.csv cung thu muc voi analysis.py."
        )
    # Doc du lieu goc va chuan hoa cac cot can tinh them truoc khi phan tich.
    df = pd.read_csv(DATA_FILE)
    return prepare_data(df)


def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    prepared = df.copy()

    # Tao Score_norm neu file dau vao chua co san cot nay.
    if "Score_norm" not in prepared.columns and "Score" in prepared.columns:
        score_min = prepared["Score"].min()
        score_max = prepared["Score"].max()
        if pd.notna(score_min) and pd.notna(score_max) and score_max != score_min:
            prepared["Score_norm"] = (prepared["Score"] - score_min) / (score_max - score_min)
        else:
            prepared["Score_norm"] = 0.0

    # Tao Grade tu Score_norm hoac Score de phuc vu phan tich hoc luc.
    if "Grade" not in prepared.columns:
        if "Score_norm" in prepared.columns:
            prepared["Grade"] = pd.cut(
                prepared["Score_norm"],
                bins=[-0.01, 0.4, 0.6, 0.8, 1.01],
                labels=["D", "C", "B", "A"],
                include_lowest=True,
            )
        elif "Score" in prepared.columns:
            prepared["Grade"] = pd.cut(
                prepared["Score"],
                bins=[-0.01, 4, 6, 8, float("inf")],
                labels=["D", "C", "B", "A"],
                include_lowest=True,
            )
        else:
            prepared["Grade"] = pd.NA

    return prepared


def capture_info(df: pd.DataFrame) -> str:
    buffer = StringIO()
    df.info(buf=buffer)
    return buffer.getvalue()


def print_section(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def save_figure(fig: plt.Figure, filename: str) -> Path:
    path = OUTPUT_DIR / filename
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def add_bar_labels(ax: plt.Axes, decimals: int = 0) -> None:
    for container in ax.containers:
        labels = []
        for value in container.datavalues:
            if decimals == 0:
                labels.append(f"{value:.0f}")
            else:
                labels.append(f"{value:.{decimals}f}")
        ax.bar_label(container, labels=labels, padding=3)


def summarize_basic_checks(df: pd.DataFrame) -> dict:
    # Gom cac chi tieu co ban de kiem tra chat luong du lieu.
    summary = {
        "shape": df.shape,
        "info": capture_info(df),
        "missing": df.isna().sum().sort_values(ascending=False),
        "describe": df.describe(include="all").transpose(),
    }
    return summary


def plot_city_distribution(df: pd.DataFrame) -> Path:
    counts = df["City"].value_counts().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(counts.index.astype(str), counts.values, color="#2E86AB")
    ax.set_title("So luong sinh vien theo thanh pho")
    ax.set_xlabel("Thanh pho")
    ax.set_ylabel("So luong sinh vien")
    ax.tick_params(axis="x", rotation=20)
    ax.bar_label(bars, padding=3)
    return save_figure(fig, "01_city_distribution.png")


def plot_class_distribution(df: pd.DataFrame) -> Path:
    counts = df["Class"].value_counts().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(counts.index.astype(str), counts.values, color="#F18F01")
    ax.set_title("So luong sinh vien theo lop")
    ax.set_xlabel("Lop")
    ax.set_ylabel("So luong sinh vien")
    ax.bar_label(bars, padding=3)
    return save_figure(fig, "02_class_distribution.png")


def plot_score_histogram(df: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(df["Score"].dropna(), bins=10, color="#6A994E", edgecolor="white")
    ax.set_title("Phan bo diem Score")
    ax.set_xlabel("Score")
    ax.set_ylabel("Tan suat")
    return save_figure(fig, "03_score_histogram.png")


def plot_mean_score_by_city(df: pd.DataFrame) -> Path:
    means = df.groupby("City", as_index=False)["Score"].mean().sort_values("Score", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(means["City"].astype(str), means["Score"], color="#457B9D")
    ax.set_title("Diem Score trung binh theo thanh pho")
    ax.set_xlabel("Thanh pho")
    ax.set_ylabel("Score trung binh")
    ax.tick_params(axis="x", rotation=20)
    ax.bar_label(bars, fmt="%.2f", padding=3)
    return save_figure(fig, "04_mean_score_by_city.png")


def plot_mean_total_by_class(df: pd.DataFrame) -> Path:
    means = df.groupby("Class", as_index=False)["Total"].mean().sort_values("Total", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(means["Class"].astype(str), means["Total"], color="#E76F51")
    ax.set_title("Total trung binh theo lop")
    ax.set_xlabel("Lop")
    ax.set_ylabel("Total trung binh")
    ax.bar_label(bars, fmt="%.2f", padding=3)
    return save_figure(fig, "05_mean_total_by_class.png")


def plot_age_vs_score(df: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(df["Age"], df["Score"], alpha=0.75, color="#8E44AD", edgecolor="white", linewidth=0.4)
    ax.set_title("Moi quan he giua Age va Score")
    ax.set_xlabel("Age")
    ax.set_ylabel("Score")
    return save_figure(fig, "06_age_vs_score.png")


def plot_grade_distribution(df: pd.DataFrame) -> Path:
    counts = df["Grade"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(counts.index.astype(str), counts.values, color="#264653")
    ax.set_title("Phan bo hoc luc theo Grade")
    ax.set_xlabel("Grade")
    ax.set_ylabel("So luong sinh vien")
    ax.bar_label(bars, padding=3)
    return save_figure(fig, "07_grade_distribution.png")


def plot_boxplot_score_by_city(df: pd.DataFrame) -> Path:
    # Boxplot giup so sanh do phan tan va tim outlier giua cac thanh pho.
    cities = sorted(df["City"].dropna().astype(str).unique())
    data = [df.loc[df["City"].astype(str) == city, "Score"].dropna() for city in cities]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.boxplot(data, labels=cities, patch_artist=True, boxprops={"facecolor": "#A8DADC"})
    ax.set_title("Boxplot Score theo thanh pho")
    ax.set_xlabel("Thanh pho")
    ax.set_ylabel("Score")
    ax.tick_params(axis="x", rotation=20)
    return save_figure(fig, "08_boxplot_score_by_city.png")


def plot_correlation_matrix(df: pd.DataFrame) -> Path:
    # Heatmap correlation cho thay bien nao co quan he cung chieu manh hon.
    columns = [col for col in ["Age", "Score", "Bonus", "Total"] if col in df.columns]
    corr = df[columns].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    image = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(columns)))
    ax.set_yticks(range(len(columns)))
    ax.set_xticklabels(columns)
    ax.set_yticklabels(columns)
    ax.set_title("Correlation giua Age, Score, Bonus, Total")
    for i in range(len(columns)):
        for j in range(len(columns)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", color="black")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    return save_figure(fig, "09_correlation_matrix.png")


def get_top_students(df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    cols = [col for col in ["ID", "Name", "Age", "Score", "Bonus", "Total", "City", "Class", "Grade"] if col in df.columns]
    return df.sort_values("Total", ascending=False).head(n)[cols]


def detect_anomalies(df: pd.DataFrame) -> dict:
    # Kiem tra bat thuong theo rule don gian thay vi dung mo hinh phuc tap.
    anomalies = {}
    if "ID" in df.columns:
        anomalies["duplicate_id"] = int(df["ID"].duplicated().sum())
    if "Age" in df.columns:
        anomalies["invalid_age"] = int((df["Age"] <= 0).sum())
    if "Score" in df.columns:
        anomalies["invalid_score"] = int((df["Score"] < 0).sum())
    if "Bonus" in df.columns:
        anomalies["invalid_bonus"] = int((df["Bonus"] < 0).sum())
    if "Total" in df.columns and {"Score", "Bonus"}.issubset(df.columns):
        diff = (df["Total"] - (df["Score"] + df["Bonus"])).abs()
        anomalies["total_mismatch"] = int((diff > 1e-6).sum())
    if "Score_norm" in df.columns:
        anomalies["score_norm_outside_0_1"] = int(((df["Score_norm"] < 0) | (df["Score_norm"] > 1)).sum())
    return anomalies


def run_analysis() -> None:
    # Chay theo dung cau truc de bai: kiem tra -> phan tich -> bieu do -> bao cao.
    ensure_output_dir()
    df = load_data()

    # PHAN 1: Kiem tra & hieu du lieu.
    print_section("PHAN 1 - KIEM TRA & HIEU DU LIEU")
    summary = summarize_basic_checks(df)
    print(f"Shape: {summary['shape']}")
    print("\nInfo:")
    print(summary["info"])
    print("\nMissing values:")
    print(summary["missing"])
    print("\nDescribe:")
    print(summary["describe"].round(2))

    # PHAN 2: Phan tich tong quan theo City va Class.
    print_section("PHAN TICH TONG QUAN")
    city_counts = df["City"].value_counts()
    class_counts = df["Class"].value_counts()
    print("So luong sinh vien theo City:")
    print(city_counts)
    print("\nSo luong sinh vien theo Class:")
    print(class_counts)

    # PHAN 3: Phan tich phan bo diem.
    print_section("PHAN TICH DIEM SO")
    print(df["Score"].describe().round(2))

    # PHAN 4: So sanh nhom giua cac thanh pho va cac lop.
    print_section("SO SANH NHOM")
    mean_score_city = df.groupby("City")["Score"].mean().sort_values(ascending=False)
    mean_total_class = df.groupby("Class")["Total"].mean().sort_values(ascending=False)
    print("Mean Score theo City:")
    print(mean_score_city.round(2))
    print("\nMean Total theo Class:")
    print(mean_total_class.round(2))

    # PHAN 5: Phan tich moi quan he giua Age va Score.
    print_section("MOI QUAN HE")
    print(df[["Age", "Score"]].corr(numeric_only=True).round(3))

    # PHAN 6: Phan tich hoc luc theo Grade.
    print_section("HOC LUC")
    print(df["Grade"].value_counts())

    # PHAN 7: Phan tich nang cao - top sinh vien, outlier, correlation.
    print_section("PHAN TICH NANG CAO")
    top_students = get_top_students(df, n=5)
    print(top_students.to_string(index=False))
    anomalies = detect_anomalies(df)
    print("\nAnomalies:")
    print(anomalies)

    print_section("VE BIEU DO")
    generated = [
        plot_city_distribution(df),
        plot_class_distribution(df),
        plot_score_histogram(df),
        plot_mean_score_by_city(df),
        plot_mean_total_by_class(df),
        plot_age_vs_score(df),
        plot_grade_distribution(df),
        plot_boxplot_score_by_city(df),
        plot_correlation_matrix(df),
    ]
    for path in generated:
        print(path)

    # PHAN 8 da duoc loai bo. Script nay chi con ket thuc o PHAN 7.


if __name__ == "__main__":
    try:
        run_analysis()
    except FileNotFoundError as exc:
        print(exc)
        print("\nHay dat students_cleaned_final.csv vao cung thu muc voi analysis.py va chay lai script.")
        raise
