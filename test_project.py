"""Run with python -m unittest -v. No network or TensorFlow is needed."""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest
from tools import add_form, evaluate, load_data, market_probability, split_data, train_models


class ProjectTests(unittest.TestCase):
    def test_schedule(self):
        data = load_data()
        self.assertEqual(len(data), 2660)
        for _, season in data.groupby("Season"):
            clubs = set(season.HomeTeam)
            self.assertEqual(len(clubs), 20)
            pairs = {(a, b) for a in clubs for b in clubs if a != b}
            self.assertEqual(set(zip(season.HomeTeam, season.AwayTeam)), pairs)
            self.assertTrue(season.Date.is_monotonic_increasing)
            self.assertEqual(season.iloc[0].FormGap, 0)
            for club in clubs:
                games = season[(season.HomeTeam == club) | (season.AwayTeam == club)]
                self.assertTrue(games.Date.is_unique)

    def test_result_cannot_change_its_own_forecast(self):
        games = load_data().iloc[:380].copy()
        original = games.FormGap.copy()
        games.loc[135, "FTR"] = "D" if games.loc[135, "FTR"] != "D" else "H"
        changed = add_form(games).FormGap
        self.assertTrue(original.iloc[:136].equals(changed.iloc[:136]))
        self.assertFalse(original.equals(changed))

    def test_split_and_scores(self):
        train, test = split_data(load_data())
        self.assertLess(train.Date.max(), test.Date.min())
        self.assertEqual((len(train), len(test)), (2280, 380))
        self.assertAlmostEqual(market_probability(3, 3, 3), 1 / 3)
        models, best, errors = train_models(train)
        self.assertEqual(best, min(errors, key=errors.get))
        table = evaluate(train, test, models)
        saved = json.loads(Path("results/keras_results.json").read_text())
        self.assertEqual(saved["sklearn_model"], best)
        self.assertAlmostEqual(saved["sklearn_score"], table.loc[best, "Brier"], places=5)
        self.assertEqual(round(table.loc[best, "Accuracy"] * len(test)), 241)

    def test_replay_form(self):
        _, test = split_data(load_data())
        # Reconstruct the points from the same badges a visitor sees.
        points = {"W": 3, "D": 1, "L": 0}
        for game in test.itertuples():
            for letters, mean in [(game.HomeResults, game.HomeForm),
                                  (game.AwayResults, game.AwayForm)]:
                self.assertLessEqual(len(letters), 5)
                expected = sum(points[r] for r in letters) / len(letters) if letters else 1
                self.assertAlmostEqual(expected, mean)

    def test_replay_refreshes_after_data_change(self):
        # A long-running Streamlit process must use the current data loader.
        app = AppTest.from_file("app.py", default_timeout=30).run()
        updated = load_data()
        city = (updated.Season == "2025/26") & (updated.HomeTeam == "Man City")
        updated.loc[city & (updated.AwayTeam == "Liverpool"), "FTHG"] = 4
        with patch("tools.load_data", return_value=updated):
            app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertIn("4 – 0", app.subheader[-1].value)

    def test_replay(self):
        app = AppTest.from_file("app.py", default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.tabs[0].metric[0].value, "49.74%")
        self.assertNotIn("Man City", app.selectbox[2].options)
        app.button[0].click().run()
        self.assertIn("3 – 0", app.subheader[-1].value)
        app.selectbox[1].select("Liverpool").run()
        self.assertNotIn("Liverpool", app.selectbox[2].options)
        self.assertNotIn("3 – 0", app.subheader[-1].value)
        app.selectbox[2].select("Bournemouth").run()
        self.assertFalse(app.exception)
        self.assertTrue(any("First game" in c.value for c in app.caption))
        app.button[0].click().run()
        self.assertIn("4 – 2", app.subheader[-1].value)

    def test_live_demo(self):
        app = AppTest.from_file("app.py", default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.header), 6)
        self.assertEqual(app.tabs[1].metric[0].value, "45.78%")
        app.selectbox[0].select("2020/21").run()
        self.assertIn("380 matches", app.caption[1].value)
        app.number_input[0].set_value(1.75).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.tabs[1].metric[0].value, "50.52%")
        self.assertFalse(app.warning)
        text = " ".join(m.value for m in app.markdown)
        self.assertIn("56.9%", text)
        self.assertIn("0.0119", text)
        self.assertIn("241 of 380", text)


if __name__ == "__main__":
    unittest.main()
