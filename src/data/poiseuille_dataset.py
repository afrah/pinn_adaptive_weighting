import numpy as np
import torch
import h5py
import pandas as pd

# Distribution and sampling percentages for Poiseuille flow
dist = "Sobol"
domainP = 0.01  # Domain physics points
inletP = 0.15  # Inlet boundary points
outletP = 0.15  # Outlet boundary points
wallP = 0.15  # Wall boundary points
initialP = 0.15  # Initial condition points
sensorP = 0.0015  # Sensor measurement points


def generate_sobol_sequence(low, high, n):
    """Generate Sobol quasi-random sequence for better space-filling sampling"""
    soboleng = torch.quasirandom.SobolEngine(dimension=1)
    bounds = [low, high]

    input_tb = soboleng.draw(n)
    result = np.floor((bounds[0] + (bounds[1] - bounds[0]) * input_tb))
    result = [int(i) for i in result]
    return result


class PoiseuilleDatasetFromFile(object):
    def __init__(self, data_file, device):
        """
        Initialize Poiseuille flow dataset from file

        Args:
            data_file (str): Path to the data file (e.g., './datasets/poiseuille.mat')
            device (torch.device): Device to load tensors on (CPU/GPU)
        """
        [domain, sensors, inlet, outlet, wall, initial] = process_file(
            data_file, domainP, sensorP, inletP, outletP, wallP, initialP, dist
        )

        # Find maximum size for dataset sizing
        max_size = np.max(
            [
                domain.shape[0],
                inlet.shape[0],
                outlet.shape[0],
                wall.shape[0],
                initial.shape[0],
            ]
        )

        # Compute normalization bounds from domain data
        self.min_x = torch.tensor(
            np.min(domain[:, 0:3], axis=0), dtype=torch.float32
        ).to(device)
        self.max_x = torch.tensor(
            np.max(domain[:, 0:3], axis=0), dtype=torch.float32
        ).to(device)

        # Domain physics points (interior)
        self.txy_domain = torch.tensor(domain[:, 0:3], dtype=torch.float32).to(device)
        self.uvp_domain = torch.tensor(domain[:, 3:6], dtype=torch.float32).to(device)

        # Inlet boundary conditions (x = x_min, typically)
        self.txy_inlet = torch.tensor(inlet[:, 0:3], dtype=torch.float32).to(device)
        self.uvp_inlet = torch.tensor(inlet[:, 3:6], dtype=torch.float32).to(device)

        # Outlet boundary conditions (x = x_max, typically)
        self.txy_outlet = torch.tensor(outlet[:, 0:3], dtype=torch.float32).to(device)
        self.uvp_outlet = torch.tensor(outlet[:, 3:6], dtype=torch.float32).to(device)

        # Wall boundary conditions (y = ±h/2, typically)
        self.txy_wall = torch.tensor(wall[:, 0:3], dtype=torch.float32).to(device)
        self.uvp_wall = torch.tensor(wall[:, 3:6], dtype=torch.float32).to(device)

        # Initial conditions (t = 0)
        self.txy_initial = torch.tensor(initial[:, 0:3], dtype=torch.float32).to(device)
        self.uvp_initial = torch.tensor(initial[:, 3:6], dtype=torch.float32).to(device)

        # Sensor measurement points
        self.txy_sensors = torch.tensor(sensors[:, 0:3], dtype=torch.float32).to(device)
        self.uvp_sensors = torch.tensor(sensors[:, 3:6], dtype=torch.float32).to(device)

        # Debugging information
        print(f"training domain shape: {self.txy_domain.shape=}, from {domain.shape=}")
        print(f"training inlet shape: {self.txy_inlet.shape=}, from {inlet.shape=}")
        print(f"training outlet shape: {self.txy_outlet.shape=}, from {outlet.shape=}")
        print(f"training wall shape: {self.txy_wall.shape=}, from {wall.shape=}")
        print(
            f"training initial shape: {self.txy_initial.shape=}, from {initial.shape=}"
        )
        print(
            f"training sensors shape: {self.txy_sensors.shape=}, from {sensors.shape=}"
        )

        self.size = max_size

    def __getitem__(self):
        """
        Return data in the format expected by PINN training

        Returns:
            tuple: (coordinate_dict, solution_dict) containing:
                - coordinate_dict: Dictionary with txy coordinates for each region
                - solution_dict: Dictionary with uvp solutions for each region
        """
        return (
            dict(
                {
                    "txy_domain": self.txy_domain,
                    "txy_inlet": self.txy_inlet,
                    "txy_outlet": self.txy_outlet,
                    "txy_wall": self.txy_wall,
                    "txy_initial": self.txy_initial,
                    "txy_sensors": self.txy_sensors,
                }
            ),
            dict(
                {
                    "uvp_domain": self.uvp_domain,
                    "uvp_inlet": self.uvp_inlet,
                    "uvp_outlet": self.uvp_outlet,
                    "uvp_wall": self.uvp_wall,
                    "uvp_initial": self.uvp_initial,
                    "uvp_sensors": self.uvp_sensors,
                }
            ),
        )

    def __len__(self):
        return self.size


def process_file(
    data_file="./datasets/poiseuille.mat",
    domainP=0.01,
    sensorP=0.005,
    inletP=0.15,
    outletP=0.15,
    wallP=0.15,
    initialP=0.15,
    dist="Sobol",
):
    """
    Process Poiseuille flow data file and extract training points

    Args:
        data_file (str): Path to the data file
        domainP (float): Percentage of domain points to sample
        sensorP (float): Percentage of sensor points to sample
        inletP (float): Percentage of inlet boundary points to sample
        outletP (float): Percentage of outlet boundary points to sample
        wallP (float): Percentage of wall boundary points to sample
        initialP (float): Percentage of initial condition points to sample
        dist (str): Sampling distribution ("Sobol" or "random")

    Returns:
        list: [domain, sensors, inlet, outlet, wall, initial] arrays
    """
    np.random.seed(42)
    percents = [domainP, sensorP, inletP, outletP, wallP, initialP]

    # Load dataset from MATLAB file
    data = h5py.File(data_file, "r")

    # Extract different regions from the dataset
    # Adjust these field names based on your actual .mat file structure
    domain = pd.DataFrame(data["poiseuille_internal"]).T.to_numpy()

    # Boundary conditions - adjust field names as needed
    poiseuille_boundaries = pd.DataFrame(data["poiseuille_boundaries"]).T.to_numpy()

    # Split boundaries based on spatial coordinates
    # For Poiseuille flow: inlet (x=x_min), outlet (x=x_max), walls (y=±h/2)

    # Inlet: typically at x = x_min
    inlet = poiseuille_boundaries[
        poiseuille_boundaries[:, 1] == poiseuille_boundaries[:, 1].min()
    ]

    # Outlet: typically at x = x_max
    outlet = poiseuille_boundaries[
        poiseuille_boundaries[:, 1] == poiseuille_boundaries[:, 1].max()
    ]

    # Walls: typically at y = ±h/2 (top and bottom walls)
    wall = poiseuille_boundaries[
        (poiseuille_boundaries[:, 1] != poiseuille_boundaries[:, 1].min())
        & (poiseuille_boundaries[:, 1] != poiseuille_boundaries[:, 1].max())
    ]

    # Initial conditions: t = 0
    initial = domain[domain[:, 0] == domain[:, 0].min()]

    # Prepare data for sampling
    data_arrays = [domain, domain, inlet, outlet, wall, initial]
    training_dataset = []

    # Sample points according to specified percentages
    for d, percent in zip(data_arrays, percents):
        if dist == "Sobol":
            # Use Sobol sequence for quasi-random sampling
            idxi = generate_sobol_sequence(0, d.shape[0], int(d.shape[0] * percent))
        else:
            # Use random sampling
            idxi = np.random.choice(
                d.shape[0], int(d.shape[0] * percent), replace=False
            )
        training_dataset.append(d[idxi, :])

    # Unpack sampled datasets
    domain = training_dataset[0]
    sensors = training_dataset[1]  # Use domain points as sensor locations
    inlet = training_dataset[2]
    outlet = training_dataset[3]
    wall = training_dataset[4]
    initial = training_dataset[5]

    # Sort datasets by time to better capture causality
    domain = domain[np.argsort(domain[:, 0])]
    sensors = sensors[np.argsort(sensors[:, 0])]
    inlet = inlet[np.argsort(inlet[:, 0])]
    outlet = outlet[np.argsort(outlet[:, 0])]
    wall = wall[np.argsort(wall[:, 0])]
    initial = initial[np.argsort(initial[:, 0])]

    return [domain, sensors, inlet, outlet, wall, initial]


# Example usage and testing
if __name__ == "__main__":
    # Test the dataset loading
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    try:
        dataset = PoiseuilleDatasetFromFile("./datasets/poiseuille.mat", device)
        coordinates, solutions = dataset.__getitem__()

        print("\nDataset loaded successfully!")
        print(f"Device: {device}")
        print(f"Dataset size: {len(dataset)}")
        print(f"Normalization bounds: min={dataset.min_x}, max={dataset.max_x}")

    except FileNotFoundError:
        print("Data file not found. Please ensure './datasets/poiseuille.mat' exists.")
    except Exception as e:
        print(f"Error loading dataset: {e}")
