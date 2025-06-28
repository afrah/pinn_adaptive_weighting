import seaborn as sns
from matplotlib import pyplot as plt
import numpy as np
from scipy.signal import savgol_filter
from scipy.interpolate import UnivariateSpline
from src.utils.color import model_color_losses
from typing import Dict, Tuple, List, Any

PLOT_STYLES = {
    "phy": "-",
    "left": "-",
    "right": "-",
    "bottom": "-",
    "up": "-",
    "initial": "-",
    "sensors": "-",
    "wall": "-",
    "domain": "-",
    "inlet": "-",
    "outlet": "-",
}


def exponential_moving_average(data, alpha=0.1):
    """Applies Exponential Moving Average (EMA) smoothing to the data."""
    ema = np.zeros_like(data)
    ema[0] = data[0]
    for i in range(1, len(data)):
        ema[i] = alpha * data[i] + (1 - alpha) * ema[i - 1]
    return ema


def smooth_loss(data, alpha=0.1, window_length=51, polyorder=3):
    """Applies a combination of EMA and Savitzky-Golay smoothing to the data."""
    ema_data = exponential_moving_average(data, alpha=alpha)
    if len(ema_data) < window_length:
        window_length = len(ema_data) - 1 if len(ema_data) % 2 == 0 else len(ema_data)
    smoothed_data = savgol_filter(
        ema_data, window_length=window_length, polyorder=polyorder
    )
    return smoothed_data


def spline_smoothing(data, s=0.5):
    """Applies spline smoothing to the data."""
    x = np.arange(len(data))
    spline = UnivariateSpline(x, data, s=s)
    return spline(x)


def smoothed_min(data):
    window_size = 1000
    min_values = np.minimum.accumulate(data)
    for i in range(window_size, len(data)):
        min_values[i] = min(data[i - window_size + 1 : i + 1])

    window_length = 51  # must be odd and less than data size
    poly_order = 3  # must be less than window_length
    smoothed_min = savgol_filter(min_values, window_length, poly_order)
    return smoothed_min


def plot_loss_history(
    ax, all_loss_history, method_name, save_path=None, y_max=None, legend=False
):
    """
    Usage:
    plot_loss_history(data_list, save_path=None, y_max=None)
    """
    SMALL_SIZE = 10  # For ticks
    MEDIUM_SIZE = 14  # For labels
    BIGGER_SIZE = 16  # For title
    LEGEND_SIZE = 12  # For legend

    # Set ggplot style
    plt.style.use("ggplot")

    def create_plot_config(
        all_loss_history: Dict[str, List[float]],
    ) -> List[Dict[str, Any]]:
        """Create plot configuration for visualization"""
        try:
            return [
                {
                    "data": all_loss_history[model_name],
                    "color": model_color_losses[model_name],
                    "name": model_name,
                    "alpha": 1.0,
                    "window": 100,
                    "show_avg": False,
                    "show_lower": False,
                    "linestyle": PLOT_STYLES[model_name],
                    "linewidth": 2,
                    "label": model_name,
                }
                for model_name in all_loss_history.keys()
            ]
        except Exception as e:
            print(f"Error creating plot configuration: {e}")
            raise

    data_list = create_plot_config(all_loss_history)

    for index, entry in enumerate(data_list):
        data = entry["data"]
        color = entry["color"]
        name = entry["name"]
        alpha = entry["alpha"]
        window = entry["window"]
        show_avg = entry["show_avg"]
        show_lower = entry["show_lower"]
        linestyle = entry["linestyle"]
        linewidth = entry["linewidth"]
        smooth_alpha = 0.1
        polyorder = 1
        smoothed_data = smooth_loss(data, smooth_alpha, window, polyorder)

        # Plot the original data
        sns.lineplot(
            x=np.arange(len(data)),
            y=smoothed_data,
            ax=ax,
            label=f"{name}",
            color=color,
            linestyle=linestyle,
            alpha=alpha,
            linewidth=linewidth,
        )

        if show_avg:
            sns.lineplot(
                x=np.arange(len(smoothed_data)),
                y=smoothed_data,
                ax=ax,
                color=color,
                linewidth=0.5,
            )
        if show_lower:
            smoothed_lower = smoothed_min(data)
            sns.lineplot(
                x=np.arange(len(smoothed_lower)),
                y=smoothed_lower,
                ax=ax,
                color=color,
                linewidth=1.5,
            )

    ax.set_yscale("log")

    # x_ticks = np.arange(0, len(data), int(len(data) / 4))
    # ax.set_xticks(x_ticks)
    # ax.set_xticklabels(x_ticks)

    ax.set_xlabel(
        f"Epochs →\n{method_name}",
        fontsize=MEDIUM_SIZE,
        color="grey",
        labelpad=10,
    )
    ax.set_ylabel("Loss (log) →", fontsize=MEDIUM_SIZE, color="grey", labelpad=10)
    ax.tick_params(axis="both", labelsize=SMALL_SIZE, colors="grey", pad=8)

    # Style spines
    ax.spines["top"].set_color("grey")
    ax.spines["bottom"].set_color("grey")
    ax.spines["left"].set_color("grey")
    ax.spines["right"].set_color("grey")

    for spine in ax.spines.values():
        spine.set_linewidth(1.5)

    ax.set_facecolor("white")
    ax.grid(True, color="lightgrey", linewidth=1.2)

    if y_max is not None:
        ax.set_ylim(top=y_max)

    ax.legend().set_visible(False)
    # existing_legend = ax.get_legend()
    # if existing_legend is not None:
    #     existing_legend.remove()

    # if legend:
    #     legend = ax.legend(
    #         loc="upper right",
    #         fontsize=LEGEND_SIZE,
    #         frameon=True,
    #         ncol=1,  # Changed to 3 columns
    #         borderaxespad=0.5,
    #         bbox_to_anchor=(1, 1),
    #         handlelength=1.5,
    #         handletextpad=0.5,
    #     )
    #     legend.get_frame().set_facecolor("white")
    #     legend.get_frame().set_alpha(0.9)
    #     legend.get_frame().set_edgecolor("black")
    #     legend.get_frame().set_linewidth(1.5)
    return ax


def plot_loss_history_dict(all_loss_history, save_path=None, y_max=None, legend=False):
    """
    Usage:
    plot_loss_history(data_list, save_path=None, y_max=None)
    """
    SMALL_SIZE = 10  # For ticks
    MEDIUM_SIZE = 14  # For labels
    BIGGER_SIZE = 16  # For title
    LEGEND_SIZE = 12  # For legend

    # Set ggplot style
    plt.style.use("ggplot")

    def create_plot_config(
        all_loss_history: Dict[str, List[float]],
    ) -> List[Dict[str, Any]]:
        """Create plot configuration for visualization"""
        try:
            return [
                {
                    "data": all_loss_history[model_name],
                    "color": model_color_losses[model_name],
                    "name": model_name,
                    "alpha": 1.0,
                    "window": 100,
                    "show_avg": False,
                    "show_lower": False,
                    "linestyle": PLOT_STYLES[model_name],
                    "linewidth": 1,
                    "label": model_name,
                }
                for model_name in all_loss_history.keys()
            ]
        except Exception as e:
            print(f"Error creating plot configuration: {e}")
            raise

    data_list = create_plot_config(all_loss_history)
    fig, ax = plt.subplots(1, 1)

    for index, entry in enumerate(data_list):
        data = entry["data"]
        color = entry["color"]
        name = entry["name"]
        alpha = entry["alpha"]
        window = entry["window"]
        show_avg = entry["show_avg"]
        show_lower = entry["show_lower"]
        linestyle = entry["linestyle"]
        linewidth = entry["linewidth"]
        smooth_alpha = 0.1
        polyorder = 1
        smoothed_data = smooth_loss(data, smooth_alpha, window, polyorder)

        # Plot the original data
        sns.lineplot(
            x=np.arange(len(data)),
            y=smoothed_data,
            ax=ax,
            label=f"{name}",
            color=color,
            linestyle=linestyle,
            alpha=alpha,
            linewidth=linewidth,
        )

        if show_avg:
            sns.lineplot(
                x=np.arange(len(smoothed_data)),
                y=smoothed_data,
                ax=ax,
                color=color,
                linewidth=0.5,
            )
        if show_lower:
            smoothed_lower = smoothed_min(data)
            sns.lineplot(
                x=np.arange(len(smoothed_lower)),
                y=smoothed_lower,
                ax=ax,
                color=color,
                linewidth=1.5,
            )

        ax.set_yscale("log")

        # x_ticks = np.arange(0, len(data), int(len(data) / 4))
        # ax.set_xticks(x_ticks)
        # ax.set_xticklabels(x_ticks)
        ax.set_xlabel("Epochs →", fontsize=MEDIUM_SIZE, color="grey", labelpad=10)
        ax.set_ylabel("Loss (log) →", fontsize=MEDIUM_SIZE, color="grey", labelpad=10)
        ax.tick_params(axis="both", labelsize=SMALL_SIZE, colors="grey", pad=8)

        # Style spines
        ax.spines["top"].set_color("grey")
        ax.spines["bottom"].set_color("grey")
        ax.spines["left"].set_color("grey")
        ax.spines["right"].set_color("grey")

        for spine in ax.spines.values():
            spine.set_linewidth(1.5)

        ax.set_facecolor("white")
        ax.grid(True, color="lightgrey", linewidth=1.2)

        # if y_max is not None:
        #     ax.set_ylim(top=y_max)
        # ax.set_xlim(left=-20)

        ax.legend().set_visible(False)

    legend_labels = []
    legend_colors = []

    for line in ax.get_lines():
        legend_labels.append(line.get_label())
        legend_colors.append(line.get_color())

    legend = fig.legend(
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.1),
        ncol=7,
        prop={"size": MEDIUM_SIZE},
        handlelength=0,
    )

    for text, color in zip(legend.get_texts(), legend_colors):
        text.set_color(color)

    legend.get_frame().set_linewidth(0)
    legend.get_frame().set_facecolor("none")

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.show()
    plt.close("all")
