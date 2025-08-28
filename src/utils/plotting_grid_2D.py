import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as tri
from mpl_toolkits.axes_grid1 import ImageGrid
from typing import List, Tuple, Optional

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

    def draw_contourf_2D(
        self,
        data: List[np.ndarray],
        nrows_ncols: Tuple[int, int],
        titles: List[str],
        xf: np.ndarray,
        yf: np.ndarray,
        grid_type: str,
        time_steps: List[int],
        model_dirname: str = "./",
        img_width: int = 10,
        img_height: int = 10,
        ticks: int = 3,
        npts: int = 200,
    ) -> None:

        
        if grid_type.lower() not in ["regular", "irregular"]:
            raise ValueError(f"Unknown grid_type: {grid_type}. Use 'regular' or 'irregular'")
        
        if grid_type.lower() == "irregular":
            x_points = np.asarray(xf)
            y_points = np.asarray(yf)
        else:  # regular
            x_grid = xf.flatten()
            y_grid = yf.flatten()
            x_points, y_points = np.meshgrid(x_grid, y_grid)

        for time_step in time_steps:
            filename = os.path.join(model_dirname, f"tricontourf_{time_step}.pdf")
            self._create_contour_plot(
                data=data,
                nrows_ncols=nrows_ncols,
                titles=titles,
                x_points=x_points,
                y_points=y_points,
                grid_type=grid_type.lower(),
                time_step=time_step,
                filename=filename,
                img_width=img_width,
                img_height=img_height,
                ticks=ticks,
                npts=npts,
            )

    def _create_contour_plot(
        self,
        data: List[np.ndarray],
        nrows_ncols: Tuple[int, int],
        titles: List[str],
        x_points: np.ndarray,
        y_points: np.ndarray,
        grid_type: str,
        time_step: int,
        filename: str,
        img_width: int,
        img_height: int,
        ticks: int,
        npts: int,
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

        # Prepare interpolation grid for irregular grids
        interpolation_data = None
        if grid_type == "irregular":
            xi = np.linspace(x_points.min(), x_points.max(), npts)
            yi = np.linspace(y_points.min(), y_points.max(), npts)
            Xi, Yi = np.meshgrid(xi, yi)
            triang = tri.Triangulation(x_points, y_points)
            interpolation_data = (Xi, Yi, triang)

        # Calculate plot parameters
        plot_params = self._calculate_plot_params(
            data, nrows_ncols, titles, time_step, grid_type, x_points
        )

        # Create individual plots
        for idx, (ax, Z, params, title) in enumerate(
            zip(grid, data, plot_params, titles)
        ):
            self._plot_single_contour(
                ax, Z, params, title, x_points, y_points, 
                time_step, grid_type, interpolation_data,
                idx, plots_per_row, n_rows, ticks
            )

        self._finalize_figure(fig, filename, img_width, img_height)

    def _calculate_plot_params(
        self,
        data: List[np.ndarray],
        nrows_ncols: Tuple[int, int],
        titles: List[str],
        time_step: int,
        grid_type: str,
        x_points: np.ndarray,
    ) -> List[dict]:
        """Calculate plotting parameters for all subplots."""
        n_rows, n_cols = nrows_ncols
        plots_per_row = n_cols
        plot_params = []

        # First pass: collect all error data to find global error range
        all_errors = []
        for row in range(n_rows):
            row_start = row * plots_per_row
            row_end = row_start + plots_per_row
            row_data = data[row_start:row_end]
            row_titles = titles[row_start:row_end]

            for i, (d, title) in enumerate(zip(row_data, row_titles)):
                d_slice = self._extract_data_slice(d, time_step, grid_type, x_points)
                if self._is_error_plot(i, title):
                    all_errors.append(d_slice)

        global_error_min = 0.0
        global_error_max = max(np.max(d) for d in all_errors) if all_errors else 0.0

        # Second pass: calculate parameters for each subplot
        for row in range(n_rows):
            row_start = row * plots_per_row
            row_end = row_start + plots_per_row
            row_data = data[row_start:row_end]
            row_titles = titles[row_start:row_end]

            # Collect solutions and errors for this row
            row_solutions = []
            for i, (d, title) in enumerate(zip(row_data, row_titles)):
                d_slice = self._extract_data_slice(d, time_step, grid_type, x_points)
                if not self._is_error_plot(i, title):
                    row_solutions.append(d_slice)

            solution_min = min(np.min(d) for d in row_solutions) if row_solutions else 0
            solution_max = max(np.max(d) for d in row_solutions) if row_solutions else 0

            # Create parameters for each plot in this row
            for i, (d, title) in enumerate(zip(row_data, row_titles)):
                if self._is_error_plot(i, title):
                    cmap = ERROR_MAP
                    vmin, vmax = global_error_min, global_error_max
                else:
                    cmap = SOLUTION_MAP
                    vmin, vmax = solution_min, solution_max

                if vmin == vmax == 0:
                    vmin += -1e-16
                    vmax += 1e-6

                plot_params.append({
                    "minmax": [vmin, vmax],
                    "kwargs": {
                        "levels": np.linspace(vmin, vmax, 50),
                        "cmap": cmap,
                        "vmin": vmin,
                        "vmax": vmax,
                    },
                })

        return plot_params

    def _extract_data_slice(
        self, 
        data: np.ndarray, 
        time_step: int, 
        grid_type: str, 
        x_points: np.ndarray
    ) -> np.ndarray:
        """Extract the appropriate data slice based on grid type."""
        if grid_type == "irregular":
            return np.asarray(data[time_step, :])
        else:  # regular
            d_slice = data[time_step] if data.ndim == 3 else data
            if d_slice.ndim == 1:
                d_slice = d_slice.reshape(x_points.shape)
            return d_slice

    def _is_error_plot(self, index: int, title: str) -> bool:
        """Determine if a plot is an error plot based on index and title."""
        return index == 2 or "error" in title.lower()

    def _plot_single_contour(
        self,
        ax,
        Z: np.ndarray,
        params: dict,
        title: str,
        x_points: np.ndarray,
        y_points: np.ndarray,
        time_step: int,
        grid_type: str,
        interpolation_data: Optional[Tuple],
        idx: int,
        plots_per_row: int,
        n_rows: int,
        ticks: int,
    ) -> None:
        """Plot a single contour subplot."""
        ax.set_aspect("equal", adjustable="box")

        # Extract data and create contour plot
        z_slice = self._extract_data_slice(Z, time_step, grid_type, x_points)

        if grid_type == "irregular":
            Xi, Yi, triang = interpolation_data
            interpolator = tri.LinearTriInterpolator(triang, z_slice)
            zi = interpolator(Xi, Yi)
            pcf = ax.contourf(Xi, Yi, zi, **params["kwargs"])
        else:  # regular
            pcf = ax.contourf(x_points, y_points, z_slice, **params["kwargs"])

        # Add colorbar
        cb = ax.cax.colorbar(
            pcf,
            ticks=np.linspace(params["minmax"][0], params["minmax"][1], ticks),
            format="%.1e",
        )
        cb.ax.tick_params(labelsize=self.labelsize)

        # Style the plot
        for spine in ax.spines.values():
            spine.set_visible(False)
        
        ax.set_title(title, fontsize=self.fontsize, pad=7)
        ax.set_xlim(x_points.min(), x_points.max())
        ax.set_ylim(y_points.min(), y_points.max())
        
        # Set ticks and labels only for bottom-left plot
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

    def _finalize_figure(
        self,
        fig: plt.Figure,
        path: str,
        img_width: int,
        img_height: int,
    ) -> None:
        """Finalize and save the figure."""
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
        plt.savefig(
            path, dpi=300, bbox_inches="tight", facecolor="white", edgecolor="none"
        )
        plt.show()
        plt.close("all")