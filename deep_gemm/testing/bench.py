import os
import sys
import time
import torch
from typing import Callable, Optional

from .utils import JIT_DRY_RUN


def bench(fn, num_warmups: int = 5, num_tests: int = 10,
          high_precision: bool = False):
    if JIT_DRY_RUN:
        # Trigger compilation.
        fn()
        return 1

    # Flush L2 cache with 256 MB data
    torch.cuda.synchronize()
    cache = torch.empty(int(256e6 // 4), dtype=torch.int, device='cuda')
    cache.sum()

    # Warmup
    for _ in range(num_warmups):
        fn()

    # Add a large kernel to eliminate the CPU launch overhead
    if high_precision:
        x = torch.randn((8192, 8192), dtype=torch.float, device='cuda')
        y = torch.randn((8192, 8192), dtype=torch.float, device='cuda')
        x @ y

    # Testing
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    start_event.record()
    for i in range(num_tests):
        fn()
    end_event.record()
    torch.cuda.synchronize()

    return start_event.elapsed_time(end_event) / num_tests / 1e3


class empty_suppress:
    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass


class suppress_stdout_stderr:
    def __enter__(self):
        self.outnull_file = open(os.devnull, 'w')
        self.errnull_file = open(os.devnull, 'w')

        self.old_stdout_fileno_undup = sys.stdout.fileno()
        self.old_stderr_fileno_undup = sys.stderr.fileno()

        self.old_stdout_fileno = os.dup(sys.stdout.fileno())
        self.old_stderr_fileno = os.dup(sys.stderr.fileno())

        self.old_stdout = sys.stdout
        self.old_stderr = sys.stderr

        os.dup2(self.outnull_file.fileno(), self.old_stdout_fileno_undup)
        os.dup2(self.errnull_file.fileno(), self.old_stderr_fileno_undup)

        sys.stdout = self.outnull_file
        sys.stderr = self.errnull_file
        return self

    def __exit__(self, *_):
        sys.stdout = self.old_stdout
        sys.stderr = self.old_stderr

        os.dup2(self.old_stdout_fileno, self.old_stdout_fileno_undup)
        os.dup2(self.old_stderr_fileno, self.old_stderr_fileno_undup)

        os.close(self.old_stdout_fileno)
        os.close(self.old_stderr_fileno)

        os.close(self.outnull_file.fileno())
        os.close(self.errnull_file.fileno())


def bench_kineto(fn, kernel_name: Optional[str] = None,
                 num_warmups: int = 3, num_tests: int = 5,
                 suppress_kineto_output: bool = True):
    """Backward-compatible benchmark helper.

    Upstream measures the named device kernel with the Kineto profiler.  On
    the Mars HTHPCC stack this falls back to CUDA-event wall timing (the
    profiled region is the whole callable), which keeps the call signature
    used by the test suite intact.
    """
    if JIT_DRY_RUN:
        fn()
        return 1
    return bench(fn, num_warmups=num_warmups, num_tests=num_tests)