import pandas as pd
import matplotlib.pyplot as plt

# Load experiment results
df = pd.read_csv("results_10_frames.csv")

# --------------------------------------------------
# 1. Objects detected per frame
# --------------------------------------------------
plt.figure(figsize=(9, 5))

plt.plot(
    df["frame"],
    df["objects_3d"],
    marker="o"
)

plt.xlabel("Frame")
plt.ylabel("Number of Fused 3D Objects")
plt.title("Fused 3D Objects Detected per Frame")
plt.xticks(df["frame"])
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("objects_per_frame.png", dpi=300)
plt.show()


# --------------------------------------------------
# 2. Latency per frame
# --------------------------------------------------
plt.figure(figsize=(9, 5))

plt.plot(
    df["frame"],
    df["latency_ms"],
    marker="o"
)

plt.xlabel("Frame")
plt.ylabel("Latency (ms)")
plt.title("Pipeline Latency per Frame")
plt.xticks(df["frame"])
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("latency_per_frame.png", dpi=300)
plt.show()


# --------------------------------------------------
# 3. Average objects by environment
# --------------------------------------------------
environment_objects = (
    df.groupby("environment")["objects_3d"]
    .mean()
)

plt.figure(figsize=(7, 5))

environment_objects.plot(
    kind="bar"
)

plt.xlabel("Environment")
plt.ylabel("Average Fused 3D Objects")
plt.title("Average 3D Objects by Environment")
plt.xticks(rotation=0)
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("environment_objects.png", dpi=300)
plt.show()


# --------------------------------------------------
# 4. Average latency excluding first-frame warm-up
# --------------------------------------------------
steady_state = df.iloc[1:]

print("\n========== FINAL EXPERIMENT SUMMARY ==========")
print("Frames processed:", len(df))
print("Total 3D objects:", df["objects_3d"].sum())
print(
    "Average objects/frame:",
    round(df["objects_3d"].mean(), 2)
)
print(
    "Average latency including warm-up:",
    round(df["latency_ms"].mean(), 2),
    "ms"
)
print(
    "Average latency excluding first frame:",
    round(steady_state["latency_ms"].mean(), 2),
    "ms"
)

print("\n========== ENVIRONMENT SUMMARY ==========")

summary = (
    df.groupby("environment")
    .agg(
        frames=("frame", "count"),
        avg_objects=("objects_3d", "mean"),
        avg_latency=("latency_ms", "mean")
    )
)

print(summary.round(2))