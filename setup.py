"""Build script for the deep_gemm Mars HTHPCC port (pure Python wheel).

The version line follows the vendor reference package (0.5.0); the PEP 440
local segment carries the mars version identifier
``<framework name><framework version>-hpcc<SDK version>``.  The SDK version
can be overridden at build time with ``DG_HPCC_SDK_VERSION``.
"""

import os
import re

from setuptools import setup, find_packages

FRAMEWORK_NAME = 'DeepGEMM'
BASE_VERSION = '0.5.1'
SDK_VERSION = os.environ.get('DG_HPCC_SDK_VERSION', '3.10.2.6')


def get_version() -> str:
    return f'{BASE_VERSION}+{FRAMEWORK_NAME}{BASE_VERSION}-hpcc{SDK_VERSION}'


def normalize_version(version: str) -> str:
    """PEP 440 normalization as applied by pip/setuptools (lowercase local
    segments); kept in sync with the recorded identifier."""
    return version.lower()


setup(
    name='deep_gemm',
    version=normalize_version(get_version()),
    description='DeepGEMM on Mars HTHPCC',
    author='deep-gemm-mars',
    author_email='dev@deep-gemm-mars.org',
    license='MIT',
    packages=find_packages(include=['deep_gemm', 'deep_gemm.*']),
    python_requires='>=3.10',
    install_requires=['torch>=2.0'],
    classifiers=[
        'Programming Language :: Python :: 3',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
    ],
)