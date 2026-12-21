from setuptools import setup

with open("README.md", "r") as fh:
    long_description = fh.read()


#def configuration(parent_package='', top_path=''):
#    config = Configuration('', parent_package, top_path)
#    return config

exec(open('lenspyx/_version.py').read())
setup(
    name='lenspyx',
    version=__version__,
    packages=['lenspyx', 'lenspyx.remapping', 'lenspyx.tests', 'lenspyx.wigners', 'lenspyx.qest'],
    url='https://github.com/carronj/lenspyx',
    author='Julien Carron',
    package_data={'lenspyx': ['data/cls/*.dat']},
    author_email='to.jcarron@gmail.com',
    description='lensed CMB sims pipe',
    install_requires=['ducc0'],
    long_description=long_description,
    long_description_content_type='text/markdown',)
 #   configuration=configuration)

