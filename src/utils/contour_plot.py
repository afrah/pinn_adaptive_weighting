import os
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import ImageGrid
from typing import List, Tuple

from src.utils.cmap import orange_cmap2


SOLUTION_MAP = "rainbow"
ERROR_MAP = orange_cmap2


class ContourPlotter:
    def __init__(
        self,
        fontsize: int = 7,
        labelsize: int = 7,
        axes_pad: Tuple[float, float] = (0.8, 0.4),  # (horizontal_pad, vertical_pad)
        cbar_pad: float = 0.02,  # padding between cbar and axis
    ):
        self.fontsize = fontsize
        self.labelsize = labelsize
        self.axes_pad = axes_pad
        self.cbar_pad = cbar_pad

    def draw_contourf_regular_2D(
        self,
        data: List[np.ndarray],
        nrows_ncols: Tuple[int, int],
        titles: List[str],
        x_points: np.ndarray,
        y_points: np.ndarray,
        gird_type: str,
        time_steps: List[int],
        filename: str = "./",
        img_width: int = 10,
        img_height: int = 10,
        ticks: int = 3,
    ) -> None:

        x_grid = x_points.flatten()
        y_grid = y_points.flatten()
        X, Y = np.meshgrid(x_grid, y_grid)

        for time_step in time_steps:
            filename = os.path.join(filename, f"tricontourf_{time_step}.pdf")
            self._create_contour_plot(
                data=data,
                nrows_ncols=nrows_ncols,
                titles=titles,
                x_points=X,
                y_points=Y,
                time_step=time_step,
                filename=filename,
                img_width=img_width,
                img_height=img_height,
                ticks=ticks,
            )

    def _create_contour_plot(
        self,
        data: List[np.ndarray],
        nrows_ncols: Tuple[int, int],
        titles: List[str],
        x_points: np.ndarray,
        y_points: np.ndarray,
        time_step: int,
        filename: str,
        img_width: int,
        img_height: int,
        ticks: int,
    ) -> None:
        fig = plt.figure()

        grid = ImageGrid(
            fig,
            111,
            direction="row",
            nrows_ncols=nrows_ncols,
            label_mode="1",
            axes_pad=self.axes_pad,
            share_all=False,
            cbar_mode="each",
            cbar_location="right",
            cbar_size="5%",
            cbar_pad=self.cbar_pad,
        )

        n_rows, n_cols = nrows_ncols
        plots_per_row = n_cols

        plot_params = []
        for row in range(n_rows):
            row_start = row * plots_per_row
            row_end = row_start + plots_per_row
            row_data = data[row_start:row_end]
            row_titles = titles[row_start:row_end]

            row_solutions = []
            row_errors = []
            for d, title in zip(row_data, row_titles):
                d_slice = d[time_step] if d.ndim == 3 else d
                if d_slice.ndim == 1:
                    d_slice = d_slice.reshape(x_points.shape)

                if "error" in title.lower():
                    row_errors.append(d_slice)
                else:
                    row_solutions.append(d_slice)

            solution_min = min(np.min(d) for d in row_solutions)
            solution_max = max(np.max(d) for d in row_solutions)

            if row_errors:
                error_min = 0.0
                error_max = max(np.max(d) for d in row_errors)

            for i, (d, title) in enumerate(zip(row_data, row_titles)):
                if i % 3 == 2:
                    cmap = ERROR_MAP
                    vmin, vmax = error_min, error_max
                else:
                    cmap = SOLUTION_MAP
                    vmin, vmax = solution_min, solution_max

                if vmin == vmax == 0:
                    vmin += -1e-16
                    vmax += 1e-6

                plot_params.append(
                    {
                        "minmax": [vmin, vmax],
                        "kwargs": {
                            "levels": np.linspace(vmin, vmax, 50),
                            "cmap": cmap,
                            "vmin": vmin,
                            "vmax": vmax,
                        },
                    }
                )

        for idx, (ax, Z, params, title) in enumerate(
            zip(grid, data, plot_params, titles)
        ):
            ax.set_aspect("equal", adjustable="box")
            pcf = ax.contourf(x_points, y_points, Z[time_step, :, :], **params["kwargs"])

            cb = ax.cax.colorbar(
                pcf,
                ticks=np.linspace(params["minmax"][0], params["minmax"][1], ticks),
                format="%.1e",
            )
            
            cb.ax.tick_params(labelsize=self.labelsize)

            for spine in ax.spines.values():
                spine.set_visible(False)
            
            ax.set_title(title, fontsize=self.fontsize, pad=7)
            ax.set_xlim(x_points.min(), x_points.max())
            ax.set_ylim(y_points.min(), y_points.max())
            
            row = idx // plots_per_row
            col = idx % plots_per_row

            if row == n_rows - 1 and col == 0:
                ax.set_xticks(np.linspace(x_points.min(), x_points.max(), 3))
                ax.set_yticks(np.linspace(y_points.min(), y_points.max(), 4))
                ax.set_xticklabels(
                    [f"{x:.1f}" for x in np.linspace(x_points.min(), x_points.max(), 3)]
                )
                ax.set_yticklabels(
                    [f"{y:.1f}" for y in np.linspace(y_points.min(), y_points.max(), 4)]
                )
                ax.set_xlabel(r"$x_1$→", fontsize=self.fontsize)
                ax.set_ylabel(r"$x_2/c$→", fontsize=self.fontsize)
                ax.tick_params(axis="both", which="major", labelsize=self.labelsize)
            else:
                ax.set_xticks([])
                ax.set_yticks([])

        self._finalize_figure(fig, filename, img_width, img_height)

    def _finalize_figure(
        self,
        fig: plt.Figure,
        path: str,
        img_width: int,
        img_height: int,
    ) -> None:
        print("img_width", img_width, "img_height", img_height)
        fig.set_size_inches(w=img_width, h=img_height)
        plt.subplots_adjust(
            left=0.05,
            right=0.95,
            bottom=0,
            top=0.12,
            wspace=0.0,
            hspace=0.05,
        )
        # plt.tight_layout(pad=0.0)
        plt.savefig(
            path, dpi=300, bbox_inches="tight", facecolor="white", edgecolor="none"
        )
        plt.show()
        plt.close("all")
