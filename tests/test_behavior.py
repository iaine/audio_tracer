
import unittest

def classify_midi(events):
    if 'note_on' in events:
        return 'generative'
    return 'playback'

class TestBehavior(unittest.TestCase):
    def test_generative(self):
        self.assertEqual(classify_midi(['note_on']), 'generative')

    def test_playback(self):
        self.assertEqual(classify_midi([]), 'playback')

if __name__ == '__main__':
    unittest.main()
