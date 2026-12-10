from setuptools import setup, find_packages

setup(
    name='pychess',
    version='0.1.0',
    description='Some chess experiments',
    author='Lars Bergmann',
    author_email='lars@bergmann82.de',
    url='https://github.com/gandie',
    packages=find_packages(include=['pychess', 'pychess.*']),
    install_requires=[
        'chess',
    ],
    extras_require={
        'rl': [
            'gymnasium>=0.29,<2',
            'stable-baselines3>=2.3,<3',
            'sb3-contrib>=2.3,<3',
        ],
    },
    scripts=[
        'bin/lbchess-pieces',
        'bin/lbchess-randomgame',
        'bin/lbchess-play',
    ],
    # package_data={'exampleproject': ['data/schema.json']}
)
