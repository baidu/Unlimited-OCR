import unittest

from utils.process_unlimitedOCR2 import convert


class PageBreakSpacingTest(unittest.TestCase):
    def test_cross_page_text(self):
        raw = ("<PAGE><BLOCK>cross_text[113,871,884,903]<FORK>"
               "GPU memory required to"
               "<PAGE><BLOCK>append_text[112,422,884,569]<FORK>"
               "prefill and retain their visual KV caches.")
        self.assertIn("required toprefill", convert(raw))
        self.assertIn("required to prefill", convert(raw, space_page_breaks=True))

    def test_other_boundaries_keep_default_output(self):
        for left, right, page_break in [
            ("无限", "识别", "<PAGE>"),
            ("inter-", "national", "<PAGE>"),
            ("left", "right", ""),
        ]:
            with self.subTest(left=left, right=right):
                raw = (f"<PAGE><BLOCK>cross_text[1,2,3,4]<FORK>{left}"
                       f"{page_break}<BLOCK>append_text[1,2,3,4]<FORK>{right}")
                self.assertEqual(convert(raw, space_page_breaks=True), convert(raw))
