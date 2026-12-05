import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


# ============================================================
# SETTINGS
# ============================================================

INPUT_FILE = "results/integrated_gradients.csv"
OUTPUT_FILE = "results/integrated_gradients_visualization.png"

TOP_N = 20


# ============================================================
# LOAD RESULTS
# ============================================================

print("=" * 60)
print("INTEGRATED GRADIENTS VISUALIZATION")
print("=" * 60)

print("\nLoading attribution results...")

df = pd.read_csv(INPUT_FILE)

print("Attribution records:", len(df))


# ============================================================
# SELECT TOP TOKENS
# ============================================================

df["absolute_importance"] = df["importance"].abs()

top_tokens = (
    df.sort_values(
        "absolute_importance",
        ascending=False
    )
    .head(TOP_N)
    .sort_values(
        "importance"
    )
)


# ============================================================
# DISPLAY TOKENS
# ============================================================

print("\nTop important tokens:")

for _, row in top_tokens.iterrows():

    print(
        f"{row['token']:20s}"
        f" {row['importance']:.6f}"
    )


# ============================================================
# CREATE VISUALIZATION
# ============================================================

plt.figure(figsize=(10, 7))

plt.barh(
    top_tokens["token"],
    top_tokens["importance"]
)

plt.xlabel("Integrated Gradients Attribution")

plt.ylabel("Token")

plt.title(
    "Top Important Tokens for SQL Injection Detection"
)

plt.tight_layout()


# ============================================================
# SAVE IMAGE
# ============================================================

Path("results").mkdir(
    exist_ok=True
)

plt.savefig(
    OUTPUT_FILE,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# COMPLETED
# ============================================================

print("\nVisualization saved to:")

print(OUTPUT_FILE)

print("\n" + "=" * 60)

print("VISUALIZATION COMPLETED")

print("=" * 60)