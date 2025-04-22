from setuptools import setup, find_packages

setup(
    name="MS5_RAGSS",
    version="0.1.0",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[],
    description="A Python library for Retrieval-augmented Generation for Subsurface Schematization.",
    author="Your Name",
    author_email="your.email@example.com",
    url="https://github.com/your-repo/MS5_RAGSS",
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.7",
)