import os
import torch
from typing import Callable

JIT_DRY_RUN = os.getenv('DG_JIT_DRY_RUN', '0') == '1'


def get_arch_major() -> int:
    """Return the device architecture major number.

    Upstream returns the CUDA compute capability major (9 for SM90, 10 for
    SM100).  On the Mars HTHPCC stack the kernels follow the SM90-class
    execution model (FP32 MQA-logits outputs, E4M3 with FLOAT32 scales), so
    this port reports 9 unless the device reports otherwise.
    """
    try:
        major, _minor = torch.cuda.get_device_capability()
        if major in (9, 10):
            return major
    except Exception:
        pass
    return 9


def test_filter(condition: Callable):
    def decorator(func):
        from functools import wraps

        @wraps(func)
        def wrapper(*args, **kwargs):
            if condition():
                func(*args, **kwargs)
            else:
                print(f'{func.__name__}:')
                print(f' > Filtered by {condition}')
                print()
        return wrapper
    return decorator


def ignore_env(name: str, condition: Callable):
    def decorator(func):
        from functools import wraps

        @wraps(func)
        def wrapper(*args, **kwargs):
            if condition():
                saved = os.environ.pop(name, None)
                func(*args, **kwargs)
                if saved is not None:
                    os.environ[name] = saved
            else:
                func(*args, **kwargs)
        return wrapper
    return decorator