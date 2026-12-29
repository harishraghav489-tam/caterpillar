from setuptools import setup

name = 'esp_robot'
setup(
    name=name,
    version='0.2.0',
    packages=[name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + name]),
        ('share/' + name, ['package.xml']),
        ('share/' + name + '/launch', ['launch/robot.launch.py']),
        ('share/' + name + '/config', ['config/robot.yaml', 'config/ekf.yaml']),
    ],
    install_requires=['setuptools'],
    entry_points={'console_scripts': [
        'driver = esp_robot.driver:main',
        'gui = esp_robot.gui:main',
        'navigator = esp_robot.navigator:main',
    ]},
)
