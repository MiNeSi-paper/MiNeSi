import numpy as np

from typing import Callable

class ObservableArray :
    def __init__(self, data:np.ndarray, callback:Callable) :
        self._array = np.array(data)
        self.callback = callback
    
    def __getitem__(self, key) :
        return self._array[key]
    
    def __setitem__(self, key, value) :
        self._array[key] = value
        self.callback()
    
    def __len__(self) :
        return len(self._array)
    
    def __repr__(self) :
        return f"ObservableArray({self._array})"
    
    def __bool__(self) :
        return bool(self._array)
    
    def __int__(self) :
        return int(self._array)
    
    def __float__(self) :
        return float(self._array)
    
    def __eq__(self, other) :
        if isinstance(other, ObservableArray) :
            return self._array == other._array
        return self._array == other

    # Expose common numpy properties/methods
    @property
    def shape(self) :
        return self._array.shape
    @property
    def dtype(self) :
        return self._array.dtype
    @property
    def size(self) :
        return self._array.size
    @property
    def ndim(self) :
        return self._array.ndim
    
    def copy(self) :
        return self._array.copy()
    
    def __array__(self) :
        return self._array