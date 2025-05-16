import unittest

from ms5_ragss.main import main


class TestMain(unittest.TestCase):
    def test_main(self):
        # Example test case
        self.assertIsNone(main())


if __name__ == "__main__":
    unittest.main()
