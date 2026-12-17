import os
import subprocess
import unittest
from unittest.mock import patch


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIPELINE = os.path.join(ROOT, "BondFlow", "experiment", "analysis", "knottin_pipeline.py")


class KnottinPipelineCondaTests(unittest.TestCase):
    def test_highfold_launch_uses_configured_conda_executable(self):
        code = r'''import os
from unittest.mock import patch
import importlib.util

spec = importlib.util.spec_from_file_location("pipeline", os.environ["PIPELINE_SCRIPT"])
pipeline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipeline)
pipeline.PROJECT_ROOT = os.environ["TEST_PROJECT_ROOT"]
pipeline.COLABFOLD_ENV_PATH = "/test/highfold"
pipeline.COLABFOLD_BIN = "/test/highfold/bin/colabfold_batch"

with patch("subprocess.Popen") as popen, patch.object(
    pipeline, "get_best_plddt_and_structure", return_value=(80.0, "/tmp/rank1.pdb")
):
    popen.return_value.stdout = iter([])
    popen.return_value.wait.return_value = 0
    result = pipeline.run_highfold_for_sequence(
        "CPIKYTCGRC", [], False, os.environ["TEST_OUTPUT"], gpu_id=0,
        msa_mode="single_sequence", num_recycle=3, num_samples=3
    )
    command = popen.call_args.args[0]
    assert command[0] == "/test/conda", command
    assert result == (80.0, "/tmp/rank1.pdb"), result
'''
        env = os.environ.copy()
        env.update(
            {
                "BOND_FLOW_CONDA_EXE": "/test/conda",
                "PIPELINE_SCRIPT": PIPELINE,
                "TEST_PROJECT_ROOT": ROOT,
                "TEST_OUTPUT": os.path.join(ROOT, "outputs", "test_pipeline_conda"),
            }
        )
        result = subprocess.run(
            ["/home/miniconda3/miniconda3/bin/conda", "run", "-p", "/home/xjt/.conda/envs/analysis", "python", "-c", code],
            cwd=ROOT,
            env=env,
            check=False,
            capture_output=True,
            text=True,
            timeout=90,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
