from setuptools import setup, find_packages

setup(
    name='notebookpkg',
    version='2.0.0',
    author='Priyansu Pattanaik',
    description='A package manager for Jupyter notebook templates',
    long_description=open('README.md').read(),
    long_description_content_type='text/markdown',
    packages=find_packages(),
    include_package_data=True,
    package_data={
        'notebookpkg': ['templates/**/*'],
    },
    install_requires=[
        'click',
        'pandas',
        'nbformat',
    ],
    entry_points={
        'console_scripts': [
            'notebookpkg=notebookpkg.cli:main',
        ],
    },
    python_requires='>=3.7',
    classifiers=[
        'Programming Language :: Python :: 3',
        'License :: OSI Approved :: MIT License',
        'Operating System :: OS Independent',
    ],
)
