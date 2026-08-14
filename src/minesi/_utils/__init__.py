import sys

from ._loader import _load_preset, _load_copy_number_db
from ._saving import _save_experiment
from ._formatter import _format_exp_to_html, _format_exp_to_str
from ._logger import CustomLogger
from ._validation import _validate_array
from ._custom import ObservableArray

__all__ = []

def _is_interactive() -> bool :
    """
    "Return True if running in an interactive terminal or Jupyter notebook."
    """
    if sys.stdin.isatty() :
        return True
    try :
        from IPython import get_ipython
        shell = get_ipython()
        if shell is not None and shell.__class__.__name__ == 'ZMQInteractiveShell' :
            return True
    except ImportError :
        pass
    
    return False