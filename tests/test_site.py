import importlib.util
import os
import re
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("make_site", os.path.join(ROOT, "tools", "make_site.py"))
make_site = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_site)


def read(*path):
    with open(os.path.join(ROOT, *path), encoding="utf-8") as f:
        return f.read()


class TestSite(unittest.TestCase):
    def test_page_shows_what_the_code_gives(self):
        page = read("docs", "index.html")
        self.assertEqual(make_site.build(page), page, "run python tools/make_site.py")

    def test_readme_tables_match(self):
        readme, data = read("README.md"), make_site.one_reply()
        one, made, off = data["prompts"], len(data["reply"].split()), make_site.elsewhere()
        rows = [(p["prompt"], p["reading"], p["low"], p["high"]) for p in (one["original"], one["reworded"])]
        rows.append((make_site.ELSEWHERE, *(make_site.share.pct(off[k]) for k in ("reading", "low", "high"))))
        for prompt, reading, low, high in rows:
            n = len(prompt.split())
            self.assertIn(f"| {n} | {100 * n / made:.0f}% | {reading} | {low} to {high} |", readme)
        self.assertIn(f"reply of {made} words", readme)
        self.assertRegex(readme, rf"decay\s+time still reads {one['one-fact']['reading']}, against {one['original']['reading']}")
        self.assertIn("{:,} - {:,} = 951 bits".format(one["original"]["none"], one["original"]["own"]), readme)
        self.assertIn("{:,} - {:,} = 688 bits".format(one["original"]["control"], one["original"]["own"]), readme)

    def test_rewording_counts_match_the_readme(self):
        for name, big, small in make_site.TEST:
            row = [ln for ln in read("README.md").splitlines() if ln.startswith(f"| {name.lower()}") or ln.startswith(f"| {name} ")][0]
            for r in (big, small):
                if r:
                    lo, p, hi = make_site.wilson(*r)
                    self.assertRegex(row, rf"{p:.0f}%\**\s\({lo:.0f} to {hi:.0f}\)")

    def test_page_never_shows_the_75_percent_alone(self):
        text = re.sub(r"<script.*?</script>|<style.*?</style>", "", read("docs", "index.html"), flags=re.S)
        for part in re.split(r"<section", text):
            if "75%" in part:
                self.assertIn("31%", part)


if __name__ == "__main__":
    unittest.main()
