import torch
import torch.nn as nn
import os

from src.utils.logger import Logging


class ClassicalSolver(nn.Module):
    def __init__(self, logger: Logging, args=None, data=None, device=None):
        super().__init__()
        self.logger = logger
        self.device = (
            device
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.running_time = 0.0
        self.config = args
        self.data = data
        self.max_eig_hessian_bc_log = []
        self.max_eig_hessian_ic_log = []
        self.max_eig_hessian_res_log = []

        self.trace_jacobian_bc_log = []
        self.trace_jacobian_ic_log = []
        self.trace_jacobian_res_log = []

        self.activation = nn.Tanh()

        self.batch_size = self.config["batch_size"]
        self.epochs = self.config["epochs"]
        self.optimizer = None
        self.scheduler = None
        self.network = self.config["network"]
        self.layers = nn.ModuleList().to(self.device)

        if self.config.get("weighting") == "RBA":
            self.weights = {
                key: torch.ones(
                    self.batch_size,
                    1,
                    dtype=torch.float32,
                    device=self.device,
                    requires_grad=False,
                )
                for key in self.config["loss_list"]
            }
            self.ETA = self.config.get("rba_eta", 0.5)  # η* (learning rate)
            self.GAMMA = self.config.get("rba_gamma", 0.5)  # γ (decay parameter)

        elif self.config.get("weighting") == "SA":
            self.sa_lr = self.config.get("sa_learning_rate", 0.001)
            self.mask_type = self.config.get(
                "mask_type",
                "polynomial",  # options: "polynomial", "sigmoid", "exponential", "softplus", "scaled_sigmoid"
            )
            self.mask_power = self.config.get("mask_power", 2)

            self.weights = nn.ParameterDict()
            for key in self.config["loss_list"]:
                self.weights[key] = nn.Parameter(
                    torch.ones(
                        self.batch_size,
                        dtype=torch.float32,
                        requires_grad=True,
                        device=self.device,
                    )
                )

        elif self.config.get("weighting") == "LRA":
            self.alpha = 0.5
            self.weights = {
                key: torch.tensor(
                    1.0,
                    requires_grad=False,
                )
                .float()
                .to(self.device)
                for key in self.config["loss_list"]
            }

        elif self.config.get("weighting") == "Grad_norm":
            self.gradnorm_alpha = self.config.get("gradnorm_alpha", 0.5)
            self.initial_losses = None
            self.weights = nn.ParameterDict(
                {
                    key: nn.Parameter(
                        torch.tensor(
                            1.0,
                            dtype=torch.float32,
                            requires_grad=True,
                            device=self.device,
                        )
                    )
                    for key in self.config["loss_list"]
                }
            )
        elif self.config.get("weighting") == "SAGrad_norm":
            self.gradnorm_alpha = self.config.get("gradnorm_alpha", 0.5)
            self.initial_losses = None
            self.sa_lr = self.config.get("sa_learning_rate", 0.001)
            self.mask_type = self.config.get(
                "mask_type",
                "polynomial",  # options: "polynomial", "sigmoid"
            )
            self.mask_power = self.config.get("mask_power", 2)

            self.weights = nn.ParameterDict()
            for key in self.config["loss_list"]:
                self.weights[key] = nn.Parameter(
                    torch.ones(
                        self.batch_size,
                        dtype=torch.float32,
                        requires_grad=True,
                        device=self.device,
                    )
                )

        for index in range(len(self.network) - 1):
            self.layers.append(
                nn.Linear(self.network[index], self.network[index + 1]).to(self.device)
            )

        self.optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, self.parameters()),
            lr=self.config["lr"],
        )
        if self.config.get("weighting") in [
            "Fixed",
            "RBA",
            "LRA",
            "Grad_norm",
            "SAGrad_norm",
        ]:
            self.scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer, step_size=10000, gamma=0.9
            )
        else:
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode="min", factor=1.0e-6, patience=10000, verbose=True
            )
        self.loss_fn = torch.nn.MSELoss()
        self.epoch_loss = {loss: 0.0 for loss in self.config["loss_list"]}

        self._initialize_logging()
        self._initialize_weights()

    def _initialize_weights(self):
        """Apply Xavier initialization to all layers."""
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

    def _initialize_logging(self):
        self.log_path = self.logger.get_output_dir()
        self.logger.print(f"checkpoint path: {self.log_path=}")
        self.loss_history = {loss: [] for loss in self.config["loss_list"]}

    def update_epoch_loss(self, losses):
        with torch.no_grad():
            for loss_type in self.config["loss_list"]:
                self.epoch_loss[loss_type] = losses.get(loss_type)
            self.update_loss_history()

    def update_loss_history(self):
        for key in self.config["loss_list"]:
            self.loss_history[key].append(self.epoch_loss[key].item())

    def forward(self, x, min_x=0.0, max_x=1.0) -> torch.Tensor:
        # x = 2.0 * (x - min_x) / (max_x - min_x) - 1.0

        for index in range(len(self.layers[:-1])):
            x = self.layers[index](x)
            x = self.activation(x)

        x = self.layers[-1](x)
        return x

    def save_state(self, epoch):
        state = {
            "args": self.config,
            "network": self.network,
            "model_state_dict": self.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "loss_history": self.loss_history,
            "log_path": self.log_path,
            "max_eig_hessian_bc_log": self.max_eig_hessian_bc_log,
            "max_eig_hessian_res_log": self.max_eig_hessian_res_log,
            "max_eig_hessian_ic_log": self.max_eig_hessian_ic_log,
            "epoch": epoch,
        }

        model_path = os.path.join(self.log_path, "model.pth")

        with open(model_path, "wb") as f:
            torch.save(state, f)

        self.logger.print(f"Model state saved to {model_path}")

    @classmethod
    def load_state(cls, file_path, map_location=None):
        if map_location is None:
            map_location = torch.device("cpu")
        with open(file_path, "rb") as f:
            state = torch.load(f, map_location=map_location)
        print(f"Model state loaded from {file_path}")
        return state
