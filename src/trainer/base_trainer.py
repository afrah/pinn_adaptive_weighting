import torch
import torch.nn as nn
import os
from src.nn.bspline import BsplineModel
from src.nn.tanh import TanhModel
from src.utils.logger import Logging


class PINNSolver(nn.Module):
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

        self.batch_size = self.config["batch_size"]
        self.epochs = self.config["epochs"]
        self.optimizer = None
        self.scheduler = None
        self.network = self.config["network"]
        
        # Initialize model
        if self.config["activation"] == "bspline":
            self.model = BsplineModel(self.network, device=self.device)
        elif self.config["activation"] == "tanh":
            self.model = TanhModel(self.network, device=self.device)
        else:
            print(f"Unknown activation: {self.config['activation']}")
            exit()
        self.model.to(self.device)
        
        # Initialize weighting method
        self._initialize_weighting()
        
        self.loss_fn = torch.nn.MSELoss()
        self.epoch_loss = {loss: 0.0 for loss in self.config["loss_list"]}

        self._initialize_logging()

    def _initialize_weighting(self):
        """Initialize weights and parameters based on weighting method."""
        weighting_method = self.config.get("weighting")
        
        if weighting_method == "RBA":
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
            self.ETA = self.config.get("rba_eta", 0.5)
            self.GAMMA = self.config.get("rba_gamma", 0.5)

        elif weighting_method == "SA":
            self.sa_lr = self.config.get("sa_learning_rate", 0.001)
            self.mask_type = self.config.get("mask_type", "polynomial")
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

        elif weighting_method == "LRA":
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

        elif weighting_method == "Grad_norm":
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

        elif weighting_method == "ConFIG":
            # ConFIG-specific initialization
            self.config_lr = self.config.get("config_lr", 0.01)
            self.config_epsilon = self.config.get("config_epsilon", 1e-8)
            
            # ConFIG doesn't use explicit weights, but we initialize for consistency
            self.weights = {
                key: torch.tensor(
                    1.0, 
                    dtype=torch.float32, 
                    requires_grad=True, 
                    device=self.device
                )
                for key in self.config["loss_list"]
            }
            
            # We'll replace the optimizer later with ConFIG optimizer
            self._use_config_optimizer = True
            
        elif weighting_method == "SOAP":
                # SOAP-specific initialization
                self.soap_lr = self.config.get("soap_lr", 0.001)
                self.soap_beta1 = self.config.get("soap_beta1", 0.9)
                self.soap_beta2 = self.config.get("soap_beta2", 0.99)
                self.soap_eps = self.config.get("soap_eps", 1e-8)
                self.soap_update_freq = self.config.get("soap_update_freq", 2)
                
                # SOAP doesn't use explicit weights but we initialize for consistency
                self.weights = {
                    key: torch.tensor(
                        1.0, 
                        dtype=torch.float32, 
                        requires_grad=False, 
                        device=self.device
                    )
                    for key in self.config["loss_list"]
                }
                
                # Flag to use SOAP optimizer
                self._use_soap_optimizer = True
                
        else:
            # Default case - no adaptive weighting
            self.weights = None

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

    def save_state(self, epoch):
        state = {
            "args": self.config,
            "network": self.network,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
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