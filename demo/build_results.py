"""Writes demo/results.js from the result files, so that no number on the page is typed by hand."""
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "pilots"))
import run_pilot as r

d, h = (json.loads((root / f"results/pilot_{k}.json").read_text()) for k in ("detergent", "detergent_holdout"))
fd, fh = (json.loads((root / f"results/frontier_{k}.json").read_text())["systems"] for k in ("detergent", "detergent_holdout"))
pl = r.Pilot(root / "data_ecuador.parquet")
e = r.forecasts(pl, pl.T - 52, pl.T)
(root / "results/forecast_ecuador.json").write_text(json.dumps(e, indent=1))
cut = lambda a, b: round(100 * (1 - a / b))
E = lambda p: p["forecast_error"]["all"]
c = lambda p, s: p["systems"][s]["cost"]
w = lambda f, s: f"{f[s]['stock_weeks']:.1f}"
a = d["assumptions"]
text = {
    "title": "The better forecast repeats on new products. The stock saving does not, yet.",
    "lead": f"Both pilots use real weekly detergent sales and a year the model had not seen. The method was built on the first 20 products and then locked. The second 20 were kept aside until then. "
            f"Forecast error is {cut(E(d)['model'], E(d)['promo_rule'])}% and {cut(E(h)['model'], E(h)['promo_rule'])}% lower than a promotion rule that a planner could keep in a spreadsheet. "
            f"The gain comes from products with strong promotions: product by product, the model was better on {d['forecast_error']['items_better_than_rule']} of 20 and {h['forecast_error']['items_better_than_rule']} of 20.",
    "table": "Each system was tuned on the year before the test. The results are averages of ten random draws of late deliveries and promotions missing from the calendar.",
    "note": f"The agent’s routine cost {cut(c(d, 'C'), c(d, 'B'))}% less than the same system without it in the first group and {cut(c(h, 'C'), c(h, 'B'))}% less in the second. In the first group a simple alarm did just as well. "
            f"Against plain high stock the picture is mixed. To serve 97% of demand, the agent needed {w(fd, 'C')} weeks of stock against {w(fd, 'A')} in the first group, but {w(fh, 'C')} against {w(fh, 'A')} in the second. "
            "Finding out when the agent is worth it is the research question of this project.",
    "limits": [
        f"Stock, costs and disruptions are assumptions: {a['late_order_chance']:.0%} of orders arrive a week late, {a['promo_missing_from_calendar']:.0%} of promotions are missing from the calendar, holding stock costs {a['holding_cost_per_year']:.0%} of its value a year, and a lost sale costs three times its margin.",
        "The sales come from a US supermarket chain in the 1990s. They test the method, not today’s market in Türkiye.",
        "Real promotions were treated as if they had been planned. In practice the calendar is less exact.",
        "In the pilots the agent followed fixed rules, so that the results can be repeated. How well a language model does the same job has not been measured yet.",
        f"On a third dataset, home and personal care sales in Ecuador, the model was about as good as a moving average: {100 * E({'forecast_error': e})['model']:.1f}% against {100 * E({'forecast_error': e})['moving_average']:.1f}% error. The gain comes mainly from strong promotions."],
    "detergent": {"name": "Pilot 1: 20 detergents", "sub": "Forecast error, this week and next week, one year"},
    "detergent_holdout": {"name": "Pilot 2: 20 other detergents", "sub": "Same measure, products kept aside until the method was locked"},
}
keep = lambda p: {"forecast_error": {"all": E(p)}, "systems": p["systems"]}
(root / "demo/results.js").write_text("const R=" + json.dumps({"detergent": keep(d), "detergent_holdout": keep(h), "text": text}, ensure_ascii=False) + ";\n")
print(json.dumps(text, indent=1, ensure_ascii=False))
