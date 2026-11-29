import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# 1. Paths & Configuration
# ==========================================
BASE_DIR = "/home/taylor33/scratch"
SAVE_DIR = "/home/taylor33/code/plots/neutron_spectra_layers"
os.makedirs(SAVE_DIR, exist_ok=True)

LAYERS = {
    0: {
        "short": "layer0_rock_cavern",
        "title": "Layer 0: Rock Cavern Boundary Only",
    },
    1: {
        "short": "layer1_cu_sphere",
        "title": "Layer 1: Copper Sphere Only",
    },
    2: {
        "short": "layer2_cu_ancient_pb",
        "title": "Layer 2: Copper Sphere + Ancient Lead",
    },
    3: {
        "short": "layer3_cu_ancient_lowbg_pb",
        "title": "Layer 3: Copper Sphere + Ancient Lead + Low-Background Lead",
    },
    4: {
        "short": "layer4_full_detector_hdpe",
        "title": "Layer 4: Full Detector with HDPE Covering",
    },
}

LABS = [
    {"name": "KamLAND", "color": "#FFBF00"},
    {"name": "Boulby",  "color": "#3F1FE0"},
    {"name": "LNGS",    "color": "#D02F9D"},
    {"name": "SNOLAB",  "color": "#3BC472"},
]

# ==========================================
# 2. Helper Functions
# ==========================================
def detect_energy_column(df):
    """Automatically finds the kinetic energy column in the Geant4 CSV."""
    candidates = [
        "KineticEnergy", "kineticEnergy", "KineticEnergy (MeV)",
        "Energy", "energy", "Energy (MeV)",
        "SecondaryEnergy", "secondaryEnergy", "Ekin", "ekin",
        "NeutronEnergy", "neutronEnergy"
    ]
    for col in candidates:
        if col in df.columns:
            return col
    for col in df.columns:
        low = col.lower()
        if ("energy" in low or "ekin" in low) and "muon" not in low and "initial" not in low:
            return col
    raise ValueError(f"Could not identify neutron energy column. Available columns: {list(df.columns)}")


def load_neutron_energies(filepath):
    """Loads CSV, filters for neutrons if needed, and returns positive energy values."""
    df = pd.read_csv(filepath)
    df.columns = df.columns.str.strip()

    for p_col in ["secondaryName", "particleName", "ParticleName", "particle"]:
        if p_col in df.columns:
            df = df[df[p_col].astype(str).str.strip() == "neutron"]
            break

    energy_col = detect_energy_column(df)
    energies = pd.to_numeric(df[energy_col], errors="coerce").dropna()
    energies = energies[energies > 0].values
    return energies, energy_col


# ==========================================
# 3. Generate Combined Multi-Panel Canvas
# ==========================================
BINS = np.logspace(-9, 4, 80)

# 3x2 grid for 5 panels (leaves bottom-right subplot blank or for a global legend)
fig, axes = plt.subplots(3, 2, figsize=(16, 15), dpi=200, sharex=True, sharey=True)
axes = axes.flatten()

detected_col_label = "Energy (MeV)"

for idx, (layer_idx, layer_info) in enumerate(LAYERS.items()):
    ax = axes[idx]

    for lab in LABS:
        lab_name = lab["name"]
        csv_path = os.path.join(BASE_DIR, f"{layer_idx}_{lab_name}.csv")

        if not os.path.exists(csv_path):
            print(f"[WARNING] Missing file: {csv_path}")
            continue

        energies, energy_col = load_neutron_energies(csv_path)
        detected_col_label = energy_col
        n_total = len(energies)

        if n_total == 0:
            print(f"[WARNING] 0 neutrons found in {csv_path}")
            continue

        ax.hist(
            energies,
            bins=BINS,
            histtype="step",
            linewidth=1.8,
            color=lab["color"],
            label=f"{lab_name} (N = {n_total:,})",
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(layer_info["title"], fontsize=11.5, fontweight="bold", pad=8)
    ax.grid(True, which="major", linestyle="--", linewidth=0.6, alpha=0.6)
    ax.grid(True, which="minor", linestyle=":", linewidth=0.4, alpha=0.35)
    ax.legend(title="Underground Laboratory", fontsize=9.5, title_fontsize=10, frameon=True, loc="upper right")

    # Show axis labels on outer edges (including bottom-right of left column and bottom-left of right column)
    if idx % 2 == 0:
        ax.set_ylabel("Counts", fontsize=11, fontweight="bold")
    if idx >= 3:
        ax.set_xlabel(f"Neutron Kinetic Energy [{detected_col_label}]", fontsize=11, fontweight="bold")
        ax.tick_params(labelbottom=True)

# Hide the unused 6th subplot slot
axes[5].axis("off")

fig.suptitle(
    "Neutron Energy Spectra Across Shielding Layers",
    fontsize=16,
    fontweight="bold",
    y=0.995,
)

plt.tight_layout(rect=[0, 0, 1, 0.975])
out_file = os.path.join(SAVE_DIR, "all_layers_neutron_spectra_combined.png")
plt.savefig(out_file, bbox_inches="tight")
plt.close(fig)

print(f"\nDone! Combined 5-layer plot saved to: {out_file}")
