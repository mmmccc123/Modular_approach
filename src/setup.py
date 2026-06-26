from setuptools import find_packages, setup
import os
from glob import glob

package_name = "modular_perception_pkg"

setup(
    name=package_name,
    version="0.0.1",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "config"), glob("perception/*.yaml")),
        (os.path.join("share", package_name, "fixtures"), glob("perception/fixtures/*.json")),
    ],
    install_requires=[
        "setuptools",
        "pyyaml",
        "requests",
        "numpy>=1.23.0,<2.0.0",
        "opencv-python",
        "torch",
        "ultralytics",
    ],
    zip_safe=True,
    maintainer="minchan",
    maintainer_email="you@example.com",
    description="Modular perception layer with Cosmos Reason2 debug mode",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "perception_node = perception.perception_main:main",
            "perception_offline = perception.perception_offline:main",
            "cosmos_debug = perception.cosmos_debug:main",
        ],
    },
)
