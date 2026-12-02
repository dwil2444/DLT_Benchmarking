import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
import fire
import os

def generate_lrt_plot(csv_path="lr_statistics_data.csv", output_name="lrt_plot.pdf", y_max=120):
    """
    Generates a high-quality vectorized bar chart for LR statistics with improved spacing.
    """
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found.")
        return

    # --- 1. Data Preparation ---
    df = pd.read_csv(csv_path)
    df_long = df.melt(id_vars="Model", var_name="Variable", value_name="LR")
    df_long[['Dataset', 'Method']] = df_long['Variable'].str.split('_', expand=True)

    # --- 2. Styling ---
    sns.set_theme(style="white", font="serif", font_scale=1.1)
    plt.rcParams.update({
        "font.family": "serif",
        "axes.labelweight": "bold",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.transparent": True
    })
    palette = {"Core": "#4C72B0", "Full": "#C44E52"} 

    # --- 3. Plotting ---
    # Increased 'aspect' to 1.2 to fix x-label overlapping
    g = sns.catplot(
        data=df_long, kind="bar", x="Dataset", y="LR", hue="Method",
        col="Model", palette=palette, alpha=0.9, edgecolor="black",
        linewidth=0.8, height=4, aspect=1.4, sharey=False, legend=False ,
    )

    # --- 4. Customization & Reference Lines ---
    threshold_value = 3.84
    for ax in g.axes.flat:
        ax.set_ylim(0, y_max)
        ax.set_facecolor("none")
        ax.axhline(threshold_value, ls='--', color='#d62728', linewidth=1.5, zorder=3)
        ax.set_title(ax.get_title().replace("Model = ", ""), fontweight='bold', fontsize=12)
        ax.set_xlabel("")
        ax.set_ylabel("Likelihood Ratio (LR)", fontweight='bold')
        ax.set_facecolor("none")

    # --- 5. Unified Legend ---
    core_patch = mpatches.Patch(color=palette["Core"], label=r'LACE-Core ($\beta_2$)')
    full_patch = mpatches.Patch(color=palette["Full"], label=r'LACE-Full ($\beta_2$)')
    threshold_line = mlines.Line2D([], [], color='#d62728', linestyle='--', linewidth=1.5, 
                                   label=r'Significance Threshold ($p=0.05$, LR $\approx$ 3.84)')

    # bbox_to_anchor=(1.01, 0.5) brings the legend much closer
    g.fig.legend(handles=[core_patch, full_patch, threshold_line], 
                 title=r"$\bf{Metric\ Components\ &\ Significance}$",
                 loc='center left', bbox_to_anchor=(0.35,-0.04), 
                 frameon=True, edgecolor='black', fontsize=10)

    # --- 6. Final Layout & Save ---
    # Increased wspace for panel separation
    g.fig.subplots_adjust(top=0.85, wspace=0.45, right=0.92)
    g.fig.suptitle("Incremental Explanatory Power of LACE Metrics", 
                   fontsize=15, fontweight='bold', y=0.98)

    plt.savefig(output_name, bbox_inches='tight', transparent=True)
    plt.close(g.fig)
    print(f"Vectorized plot saved as {output_name}")

if __name__ == "__main__":
    fire.Fire(generate_lrt_plot)
