"""The engine writes predictions.csv in the current folder, as an exported notebook does: run the tests in a temporary one."""
import os
import tempfile

os.chdir(tempfile.mkdtemp())
