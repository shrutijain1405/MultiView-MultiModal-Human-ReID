"""Run all checks, optionally retaining generated-video review artifacts."""
import argparse
import json
import os
from pathlib import Path
import sys
import unittest

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts',type=Path)
    parser.add_argument('--report',type=Path)
    args=parser.parse_args()
    if args.artifacts:
        os.environ['VIDEO_MOSAIC_TEST_ARTIFACTS']=str(args.artifacts.resolve())
    suite=unittest.defaultTestLoader.discover(str(Path(__file__).parent/'tests'))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    if args.report:
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(json.dumps({'tests_run':result.testsRun,'failures':len(result.failures),
            'errors':len(result.errors),'skipped':len(result.skipped),'passed':result.wasSuccessful(),
            'failure_details':[{'test':str(test),'traceback':trace} for test,trace in result.failures+result.errors]},indent=2)+'\n')
    sys.exit(0 if result.wasSuccessful() else 1)
