import warnings
import shutil

import numpy as np

# Default to False
GPU_AVAILABLE = False
cp = None
cps = None

if shutil.which("nvidia-smi") is not None:
    try :
        import cupy as cp
        import cupyx.scipy.sparse as cps
        cp.cuda.Device(0).compute_capability 
        GPU_AVAILABLE = True
    except Exception as e :
        warnings.warn(f"GPU detected but CuPy failed to initialize - {e}")
        GPU_AVAILABLE = False
        cp = None
else :
    GPU_AVAILABLE = False
    cp = None

if GPU_AVAILABLE and cp is not None:
    ARRAY_TYPES = (np.ndarray, cp.ndarray)
else:
    ARRAY_TYPES = (np.ndarray)