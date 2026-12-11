import sys
import logging

class ColoredFormatter(logging.Formatter):
    """
    Custom formatter 
    """
    # ANSI color codes
    COLORS = {
        'INFO': '\033[90m',             # Muted gray
        'WARNING': '\033[33m',          # Orange
        'RESET': '\033[0m'              # Reset to default
    }
    
    def format(self, record):
        # Get the original formatted message
        message = super().format(record)
        
        # Add color based on level
        if record.levelname in self.COLORS:
            color = self.COLORS[record.levelname]
            reset = self.COLORS['RESET']
            return f"{color}{message}{reset}"
        
        return message

class CustomLogger(logging.Logger) :
    """
    Custom logger.
    """
    def __init__(self, name, level=logging.INFO, handlers=None) :
        if level is None :
            level = logging.WARNING
        super().__init__(level=level, name=name)

        # Create console handler if it doesn't exist
        if handlers is None :
            output_stream = sys.stdout

            console_handler = logging.StreamHandler(output_stream)
            console_handler.setLevel(logging.INFO)
            
            # Create colored formatter
            formatter = ColoredFormatter('%(levelname)s - %(message)s')
            console_handler.setFormatter(formatter)

            self.addHandler(console_handler)
        else :
            for handler in handlers :
                self.addHandler(handler)
    