import numpy as np


def lp_error(pred, exact, text, logger, p=2):
    """Root Mean Square Error"""
    mse = np.mean((pred - exact) ** 2)
    rmse = np.sqrt(mse)
    logger.print("%s RMSE: %5.3e" % (text, rmse))
    return rmse
