from typing import Annotated
import numpy.typing as npt
import numpy as np

Vector3 = Annotated[npt.NDArray[np.float64], "shape (3,)"]
Vector6 = Annotated[npt.NDArray[np.float64], "shape (6,)"]
Matrix33 = Annotated[npt.NDArray[np.float64], "shape (3, 3)"]
Matrix66 = Annotated[npt.NDArray[np.float64], "shape (6, 6)"]
Matrix36 = Annotated[npt.NDArray[np.float64], "shape (3, 6)"]
Matrix63 = Annotated[npt.NDArray[np.float64], "shape (6, 3)"]
Matrix3x6 = Annotated[npt.NDArray[np.float64], "shape (3, 6)"]
Matrix6x3 = Annotated[npt.NDArray[np.float64], "shape (6, 3)"]
