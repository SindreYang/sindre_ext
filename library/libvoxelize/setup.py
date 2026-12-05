"""构建统一命名空间的体素化原生扩展。"""
from setuptools import Extension, setup
from Cython.Build import cythonize

setup(name="libvoxelize", version="0.0.0", packages=["libvoxelize"],
      package_dir={"libvoxelize": "."},
      ext_modules=cythonize([Extension("libvoxelize.voxelize", ["voxelize.pyx"], include_dirs=["."])],
                            compiler_directives={"language_level": 3}))
