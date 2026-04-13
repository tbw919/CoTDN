import os
import sys
from datetime import datetime


def setup_logger(log_dir: str):
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")

    class TeeLogger:
        def __init__(self, terminal, file):
            self.terminal = terminal
            self.file = file

        def write(self, msg):
            self.terminal.write(msg)
            if not self.file.closed:
                self.file.write(msg)

        def flush(self):
            self.terminal.flush()
            if not self.file.closed:
                self.file.flush()

    f = open(log_file, "w", encoding="utf-8")
    sys.stdout = TeeLogger(sys.stdout, f)
    print(f"[log] started: {datetime.now()}  -> {log_file}")
    return f
