from setuptools import find_packages, setup

package_name = 'webcam_publisher'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='bryan',
    maintainer_email='bryan@todo.todo',
    description='TODO: Package description',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'webcam_node = webcam_publisher.webcam_node:main',
            'webcam_cali_node = webcam_publisher.webcam_with_cali_node:main',
            'perspective_node = webcam_publisher.perspective_node:main',
            'color_detection_node = webcam_publisher.color_detection_node:main',
            'object_detection = webcam_publisher.object_detection:main',
        ],
    },
)
