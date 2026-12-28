# Agentic AI-driven demand forecasting and inventory optimization for FMCG supply chains

A planning agent for the moment when the plan breaks: a promotion moves, a delivery is late, demand jumps. It forecasts again, costs the options and recommends an order. A person approves it.

Graduation project by Aziz Berkan Hoşgül, Industrial Engineering, Izmir University of Economics.

![Demo: a late promotion message, the new forecast and the recommended order](screenshots/demo.png)

## One agent, three tools

| Part | Job | How |
|---|---|---|
| Forecast tool | Weekly demand with a likely range | LightGBM, one model for all items |
| Inventory tool | When to order and how much | Mixed-integer model, HiGHS |
| Risk tool | Items that may run out this week | Stock against the forecast range |
| Planning agent | Chooses the tool, reads news, explains one recommendation | Fixed rules (`agent.py`) or a language model (`llm.py`) |

The agent never calculates. Every number comes from a tool, and `llm.py` rejects an answer with a number that no tool returned.

## Pilot results

Real weekly detergent sales of a US supermarket chain. One test year that the model had not seen.

| | Pilot 1: 20 products | Pilot 2: 20 other products |
|---|---|---|
| Forecast error: moving average | 103.2% | 59.9% |
| Forecast error: promotion rule | 56.6% | 45.1% |
| **Forecast error: this model** | **44.0%** | **36.6%** |
| Products where the model beats the promotion rule | 9 of 20 | 7 of 20 |
| Cost of the agent against the same system without it | 4% lower | 11% lower |
| Stock for 97% of demand served: agent / fixed weeks of stock | 5.3 / 7.6 weeks | 9.8 / 7.5 weeks |

The forecast gain repeats. It comes from products with strong promotions. The stock saving against a simple high-stock rule does not repeat.

## How the method changed

The first two versions lost to the simple rule on pilot 1. Their safety stock ignored late deliveries and surprise promotions, and the second one used urgent deliveries to refill it (`results/earlier/`). The third version was locked before pilot 2. After pilot 2, a try with a rolling average and a looser warehouse limit did not change the picture (`results/after_lock/`), so the locked version is the one reported.

## Assumptions

The data has sales, prices and promotions. It has no stock, lead times or costs. `ASSUME` in `pilots/run_pilot.py` lists what was assumed: one week lead time, 10% of orders one week late, 25% of promotions missing from the calendar, 25% holding cost a year, a lost sale costs three times its margin. Real promotions were treated as planned. Three weeks are missing from the data and were left out.

The language model version is tested with a scripted stand-in only. How well a live model does the job has not been measured.

## Run it

```bash
pip install -r requirements.txt
python -m pytest tests
python pilots/prepare_data.py detergent wlnd.csv upclnd.csv
python pilots/run_pilot.py detergent
```

`demo/` holds the web demo. `demo/check_plan.py` compares its planner with the Python optimiser.

## Data

Raw data is not in this repository. `demo/data.js` holds chain-level weekly totals of eight products for the demo.

- Dominick's Finer Foods: James M. Kilts Center for Marketing, University of Chicago Booth School of Business. For academic research only.
- Store Sales, Corporación Favorita, Kaggle.

## How it was built

The code was written together with Claude (Anthropic) and checked with the tests in `tests/`.
