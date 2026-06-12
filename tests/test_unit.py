
import unittest, json

class TestCore(unittest.TestCase):
    def test_json_format(self):
        data = [{"app":"a","midi":"x","model":"y","vendor":"z","geo":"g"}]
        self.assertTrue(isinstance(data, list))

    def test_required_keys(self):
        d = {"app":"a","midi":"x","model":"y","vendor":"z","geo":"g"}
        for k in ['app','midi','model','vendor','geo']:
            self.assertIn(k, d)

if __name__ == '__main__':
    unittest.main()
