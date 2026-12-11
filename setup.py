# -*- coding: utf-8 -*-
# Compatibility shim: project metadata is provided entirely by pyproject.toml
# (PEP 621). This minimal setup.py only keeps legacy commands working:
#   python setup.py sdist                         # build sdist into dist/
#
# Recommended workflow (build + publish to public PyPI):
#   python -m build                               # build sdist + wheel
#   twine upload dist/*                           # publish to public PyPI
from setuptools import setup
setup()