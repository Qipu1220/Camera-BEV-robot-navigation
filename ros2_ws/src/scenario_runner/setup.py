from setuptools import setup

package_name = "scenario_runner"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    extras_require={"test": ["pytest"]},
    zip_safe=True,
    maintainer="TODO",
    maintainer_email="maintainer@example.com",
    description="Closed-loop safety scenarios that need no GPU.",
    license="TODO: License declaration",
    entry_points={"console_scripts": [
        "run = scenario_runner.run:main",
        "make_proxy_model = scenario_runner.make_proxy_model:main",
        "record_dataset = scenario_runner.record:main",
    ]},
)
