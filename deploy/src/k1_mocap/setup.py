from setuptools import setup, find_packages
from glob import glob

setup(
    name="k1_mocap",
    version="0.1.0",
    packages=find_packages(),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/k1_mocap"]),
        ("share/k1_mocap", ["package.xml"]),
        ("share/k1_mocap/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    entry_points={
        "console_scripts": [
            "laptop = k1_mocap.laptop:main",
            "robot = k1_mocap.robot_node:main",
            "viewer = k1_mocap.viewer:main",
            "gui = k1_mocap.gui:main",
        ]
    },
)
