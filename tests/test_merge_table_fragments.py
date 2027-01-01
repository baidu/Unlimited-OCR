import unittest
from unittest.mock import patch

from utils import process_unlimitedOCR2 as ocr


class MergeTableFragmentsTest(unittest.TestCase):
    def test_only_possible_headers_are_normalized(self):
        rows = [f'<tr><td>{i}</td></tr>' for i in range(100)]
        repeated = rows[:ocr.MAX_HEADER_ROWS + 1]
        first = '<table class="report">' + ''.join(rows) + '</table>'
        second = '<table>' + ''.join(repeated) + '</table>'

        with patch.object(ocr, '_row_key', wraps=ocr._row_key) as key:
            merged = ocr._merge_table_fragments([first, second])

        # The repeated row just beyond the header limit is still data.
        expected = '<table class="report">' + ''.join(rows + repeated[-1:])
        self.assertEqual(merged, expected + '</table>')
        self.assertLessEqual(key.call_count, 2 * ocr.MAX_HEADER_ROWS)

    def test_later_pages_still_match_only_the_first_fragment(self):
        header = '<tr><th>Item</th></tr>'
        body = '<tr><td>Data</td></tr>'
        first = '<table>' + header + '</table>'
        later = '<table>' + header + body + '</table>'
        self.assertEqual(
            ocr._merge_table_fragments([first, later, later]),
            '<table>' + header + body + body + '</table>',
        )


if __name__ == '__main__':
    unittest.main()
