"""Do the pilot results survive other assumptions? Each case is tuned again on the year before the test.

python pilots/sensitivity.py detergent
"""
import sys

import run_pilot as r

CASES = {"_service1": {"lost_sale_multiple": 1.0}, "_service5": {"lost_sale_multiple": 5.0}, "_urgent25": {"urgent_extra_cost": 0.25},
         "_calm": {"late_order_chance": 0.0, "promo_missing_from_calendar": 0.0}, "_rough": {"late_order_chance": 0.2, "promo_missing_from_calendar": 0.5}}
if __name__ == "__main__":
    for tag, a in CASES.items():
        r.main(sys.argv[1], seeds=4, assume=a, tag=tag, tune_seeds=1)
