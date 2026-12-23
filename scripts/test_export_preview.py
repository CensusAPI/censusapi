import unittest

import export_preview as ep


def row(name, relationship, frame="1", line=1):
    return {"name": name, "relationship": relationship, "frame": frame, "line": line}


class NameTests(unittest.TestCase):
    def names(self, *rows):
        return [(r["surname"], r["given"], r["inferred"]) for r in ep.resolve(rows)]

    def test_family_takes_the_heads_surname_and_a_hired_man_keeps_his_own(self):
        got = self.names(
            row("Zollinger Lee W ⊗", "Head"), row("Alice M", "wife"), row("Gates John", "Hired man"),
            row("— Mary Ann", "Daughter"),
        )
        self.assertEqual(got, [
            ("Zollinger", "Lee W", False), ("Zollinger", "Alice M", True),
            ("Gates", "John", False), ("Zollinger", "Mary Ann", True),
        ])

    def test_surname_rewritten_at_the_top_of_a_page(self):
        got = self.names(row("Longbottom Geo", "Head"), row("Longbotton Elizabeth", "Wife", "2"), row("Weller Jeraldine D", "Daughter", "3"))
        self.assertEqual(got[1], ("Longbotton", "Elizabeth", False))
        self.assertEqual(got[2], ("Weller", "Jeraldine D", False))

    def test_a_daughter_with_two_given_names_is_not_split(self):
        self.assertEqual(self.names(row("Baker Wm", "Head"), row("Jean Avis", "Daughter"))[1], ("Baker", "Jean Avis", True))

    def test_relative_with_another_surname(self):
        self.assertEqual(self.names(row("Fraher Dennis", "Head"), row("Flynn Vincent P.", "Nephew"))[1], ("Flynn", "Vincent P", False))

    def test_stepdaughter_with_a_full_name(self):
        self.assertEqual(self.names(row("Finch Chas R", "Head"), row("Schlipf. Janet S.", "Daughter"))[1], ("Schlipf", "Janet S", False))

    def test_given_name_and_initial_is_not_a_surname(self):
        self.assertEqual(self.names(row("Trost Frank", "Head"), row("Alta S", "Head"))[1], ("Trost", "Alta S", True))

    def test_mc_is_joined(self):
        self.assertEqual(self.names(row("Mc Pherson Dewey", "Head"))[0], ("McPherson", "Dewey", False))

    def test_tidy(self):
        self.assertEqual(ep.tidy("relationship", "House Keeper."), "House keeper")
        self.assertEqual(ep.tidy("sex", "7"), "")
        self.assertEqual(ep.clean("⊗ — Louise E."), "Louise E")


if __name__ == "__main__":
    unittest.main()
