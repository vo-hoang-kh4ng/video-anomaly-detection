"""
Setup script for Video Anomaly Detection System
"""

from setuptools import setup, find_packages
import os

# Read README for long description
def read_readme():
    with open("README.md", "r", encoding="utf-8") as fh:
        return fh.read()

# Read requirements
def read_requirements():
    with open("requirements.txt", "r", encoding="utf-8") as fh:
        return [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="video-anomaly-detection",
    version="1.0.0",
    author="Video Anomaly Detection Team",
    author_email="your.email@example.com",
    description="Real-time anomaly detection in video streams using YOLOv8 and ComplexVAD",
    long_description=read_readme(),
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/video-anomaly-detection",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Image Recognition",
        "Topic :: Multimedia :: Video :: Display",
    ],
    python_requires=">=3.8",
    install_requires=read_requirements(),
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=4.0.0",
            "black>=22.0.0",
            "flake8>=5.0.0",
            "mypy>=0.991",
        ],
        "datasets": [
            "scipy>=1.9.0",  # For loading .mat files
            "h5py>=3.7.0",   # For HDF5 files
        ],
        "gpu": [
            "torch>=2.0.0+cu118",
            "torchvision>=0.15.0+cu118",
        ]
    },
    entry_points={
        "console_scripts": [
            "anomaly-detect=main:main",
            "anomaly-api=api.main:main",
            "anomaly-test=test_system:run_comprehensive_test",
        ],
    },
    include_package_data=True,
    package_data={
        "": ["config/*.yaml", "*.md", "*.txt"],
    },
    zip_safe=False,
)
