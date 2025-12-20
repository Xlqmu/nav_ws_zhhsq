from distutils.core import setup
from catkin_pkg.python_setup import generate_distutils_setup

d = generate_distutils_setup(
    packages=['speak_moudle'],
    package_dir={'': 'src'}
)

setup(**d)
