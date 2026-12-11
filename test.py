import importlib.metadata
import shutil
import subprocess
import unittest

class MiNeSiInstallationTest(unittest.TestCase):
    def test_import_and_metadata(self):
        import minesi

        self.assertEqual(minesi.__version__, "2.0.0")
        self.assertEqual(importlib.metadata.version("minesi"), "2.0")

    def test_command_line_entry_point(self):
        mns = shutil.which("mns")
        self.assertIsNotNone(mns, "The 'mns' command is not installed")
        result = subprocess.run(
            [mns, "--help"],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Usage", result.stdout)

    def test_small_simulation(self):
        import numpy as np
        import minesi as mns

        exp = mns.CrossectionalExperiment(
            num_samples=2,
            num_taxa=3,
            seed=42,
        )
        exp.generate_network(
            topology="ER",
            topology_params={"p": 0.75},
            competition_ratio=0.1,
            toxic_ratio=0.1,
        )
        exp.generate_matrices(format="dense", motifs=False)
        exp.make_dynamics()
        exp.initialize_samples(species_per_sample=3)
        exp.run(parallel=False)
        exp.generate_count_table()

        self.assertEqual(exp.num_taxa, 3)
        self.assertEqual(exp.N.shape, (3, 2))
        np.testing.assert_allclose(exp.N, exp.N_traj[-1])
        self.assertTrue(np.isfinite(exp.N).all())
        self.assertEqual(exp.count_table.shape, (3, 2))
        self.assertGreaterEqual(exp.N.min(), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
