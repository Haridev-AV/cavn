
import sys
import os
import unittest

if __name__ == '__main__':
    # Ensure current directory is in path
    sys.path.append(os.getcwd())
    
    loader = unittest.TestLoader()
    suite = loader.discover('tests')
    
    with open('test_results.txt', 'w') as f:
        runner = unittest.TextTestRunner(stream=f, verbosity=2)
        result = runner.run(suite)
    
    # Print to stdout too just in case
    # NO, don't pollutestdout as command_status truncates.
    
    if not result.wasSuccessful():
        sys.exit(1)
