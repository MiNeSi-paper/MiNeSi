import time
import numpy as np
import logging
from typing import Any, Optional
from numpy.typing import ArrayLike

class ShapeError(Exception) :
    pass

def _validate_array(arr:ArrayLike, name:str, expected_shape:Optional[tuple]=None, dtype:Optional[Any]=None) -> np.ndarray :
    """Validate and convert array inputs."""
    if not isinstance(arr, np.ndarray) :
        try :
            arr = np.array(arr)
            if dtype is not None :
                arr = arr.astype(dtype)
        except Exception as e :
            raise TypeError(f"{name} must be a numpy array or convertible to numpy array.") from e
    
    if expected_shape is not None :
        # Handle cases where the input array has one less dimension than expected but can be reshaped
        if len(arr.shape) == (len(expected_shape) - 1) :
            if np.isin(1, expected_shape) and np.all(np.isin(arr.shape, expected_shape)) :
                arr = arr.reshape(*expected_shape)
            else :
                raise ShapeError(f"{name} has shape {arr.shape}, but expected {expected_shape}.")
        else :
            if arr.shape != expected_shape :
                raise ShapeError(f"{name} has shape {arr.shape}, but expected {expected_shape}.")    
    
    return arr