"""构建 libmesh 包及其三角形哈希扩展。"""
import numpy
from setuptools import Extension, setup
from Cython.Build import cythonize

setup(name="libmesh", version="0.0.0", packages=["libmesh"],
      package_dir={"libmesh": "."},
      ext_modules=cythonize([Extension("libmesh.triangle_hash", ["triangle_hash.pyx"], language="c++")],
                            compiler_directives={"language_level": 3}),
      include_dirs=[numpy.get_include()])
