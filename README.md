# Campaign-Simulation

# AI-Powered Marketing Campaign Simulator

Predict whether a supermarket coupon campaign will make money **before** spending on it.

DEPI Graduation Project · Microsoft Machine Learning Engineer track · ITC (Information Technology Colleague) · 2026 / 2027
Supervised by **Eng. Sara Abdelmoaty**

---

## The problem

Supermarkets send coupon campaigns to thousands of households, but they cannot tell before launch whether a campaign will earn more than it gives away in discounts.

In the real data:
- Only **12.3%** of households that received a campaign used a coupon.
- A simple before-and-after comparison shows **+30–170%** extra spending, while the real effect measured with matched difference-in-differences is only about **5%**.

## The solution

A simulator built on real purchase data. It:
1. groups households into customer segments,
2. predicts who will use the coupon,
3. simulates the campaign on **10,000 virtual customers**, **2,000 times**, and
4. reports the chance of success, the expected extra profit with a range, and tested suggestions to improve the campaign.

A Streamlit app wraps it. You can enter a campaign by hand or upload the ad image, and a local AI vision model reads the ad and fills in the settings.

---

## Data

**Dunnhumby – ["The Complete Journey"](https://www.dunnhumby.com/source-files/)**: 2,500 households, 711 days (102 weeks) of shopping, 30 campaigns (Type A 5, Type B 19, Type C 6).

- **Cleaning:** 2,595,732 transaction lines went down to 2,551,834. That removed 43,898 lines (1.7%).
- **Household × campaign table:** 75,000 rows, of which 7,208 were exposed and 889 redeemed (12.3%).
- **No synthetic data:** only real records are used.

## Pipeline (one Google Colab notebook, stages 1–6)

| Stage | Question | Output |
|---|---|---|
| 1. Cleaning | Is the data clean and ordered? | Clean purchases, households and household × campaign tables |
| 2. Segments | Who are the customers? | 4 segments with KMeans (K = 4, silhouette 0.227) |
| 3. Past campaigns | Did past campaigns really raise spending? | Real lift per segment (matched DiD) |
| 4a. Response model | Who will use the coupon? | R per customer (HGB, AUC 0.827) |
| 4b. Elasticity | How much does a discount raise buying? | β per segment |
| 4c. Baseline | How much do they buy without a campaign? | P_WEEK and value per segment × product |
| 4d. Formula | How do we combine all this? | Purchase formula with the campaign, plus the K factor |
| 5. Simulation | How much will a campaign earn? | Profit of every setup and the best setup |
| 6. Validation | Can we trust the result? | Backtest and sensitivity analysis; exports `engine_params.json` and `baseline_with_units.csv` |

On top of the notebook:

| Stage | Question | Output |
|---|---|---|
| 7. Ad + AI | What is in the ad image? | Ad read by a local vision model |
| 8. Suggestions | What should we change so the campaign earns? | Best changes, each one tested in the simulator |
| 9. App | How can anyone use this? | Streamlit app showing success %, failure % and suggestions |

### Customer segments

| Segment | Share | Real lift (DiD) | β | K |
|---|---|---|---|---|
| Regular full-price | 30% | 6.5% | 0.779 | 0.94 |
| Occasional / lapsing | 24% | 1.8% | 0.789 | 1.00 |
| Discount seekers | 26% | 14.3% | 1.403 | 1.00 |
| Loyal high spenders | 20% | 2.1% | 1.298 | 0.11 |

Loyal customers redeem many coupons, but they would buy anyway. The K factor removes this cannibalization, so the simulator does not recommend targeting them.

### Response models

These models predict who redeems. The test set has 2,318 rows and the train set 4,259 rows, with a time split.

| Model | AUC | PR-AUC | Top-10% precision |
|---|---|---|---|
| Rule (past coupons) | 0.795 | 0.410 | 47.9% |
| Logistic Regression | 0.824 | 0.473 | 55.2% |
| **HGB (chosen)** | **0.827** | **0.525** | **57.8% (4.1× lift)** |
| MLP | 0.807–0.831 | 0.478–0.530 | 56–59% |

### Simulation formula

Per customer and week:

```
p1     = min(1, p0 * (1 + K * R * a * (exp(beta * d) - 1)))   average with the campaign
q      = min(1, P_MEAN * R)                                   chance the customer uses the coupon
p_user = min(1, p0 + (p1 - p0) / q)                           purchase rate of coupon users
profit = q * ((p_user - p0) * V * margin - p_user * V * d)    only coupon users get the discount
```

**Chance of success** is the share of 2,000 runs with profit > 0. Each run uses different plausible values for the uncertain inputs: β ±30%, post-campaign discount 15–35%, responsiveness ±20%, and the ad effect.

---

## Results

- **Setups:** 1,575 campaign setups simulated, of which **276 are profitable**.
- **Best setup:** SOFT DRINKS × Discount seekers × Type A × 10% off, giving **+$68.5 per 1,000 customers per 4 weeks**.
- **Backtest on 22 real campaigns:** MAE **2.39 pp**, against 4.10 and 3.90 for simple methods. Spearman rank correlation is 0.71.
- **Monte Carlo vs the exact formula:** 0.16% gap.
- **Checks:**
  - A 0% discount gives $0 profit.
  - Discount seekers are the best target in 12 of 13 sensitivity scenarios.
- **Ad reader:** 4 / 4 test ads read correctly after the prompt fix.

**App example:** a cola 12-pack for Discount seekers, 10,000 customers, 4 weeks.

| Setting | Chance of success | Expected profit | Range |
|---|---|---|---|
| 40% off (the original ad) | 0% | −$8,107 | −$9,556 … −$6,654 |
| 10% off (the simulator's suggestion) | 100% | +$913 | $331 … $1,358 |

**Main assumption:** a 25% gross margin, which can be changed in the app.

---

## Project structure

```
project/
├── app/
│   ├── app.py              Streamlit app
│   ├── sim_engine.py       Simulation engine (shared logic with the notebook)
│   ├── ad_reader.py        Reads the ad image, explains results in plain words
│   ├── requirements.txt
│   └── data/
│       ├── engine_params.json        exported from the notebook (stage 6)
│       └── baseline_with_units.csv   exported from the notebook (stage 6)
├── ads/                    4 test ads (fictional brand "FIZZ UP")
└── ITC_Deliverables/       presentation, booklet, infographic, video, submission form, diagrams
```

The analysis notebook (`DEPI_Project_2_(2).ipynb`) and the cleaned data are on Google Drive.

---

## Running the app

```bash
pip install -r app/requirements.txt
streamlit run app/app.py
```

Then open http://localhost:8501.

### AI helper (optional)

The app picks what is available:

| Option | What you need |
|---|---|
| **Local model (free, default)** | Install [Ollama](https://ollama.com), then run `ollama pull qwen3-vl:4b-instruct`. No internet or key is needed. The first read takes 1–2 minutes while the model loads. |
| **Claude** | An `ANTHROPIC_API_KEY`, set as an environment variable or in `.streamlit/secrets.toml`. Never put the key in the code. |
| **No AI** | Fill in the ad details by hand. |

Optional environment variables:

| Variable | Default | What it sets |
|---|---|---|
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server address |
| `SIM_VISION_MODEL` | `qwen3-vl:4b-instruct` | Local vision model |
| `SIM_DATA` | `app/data` | Folder with the two exported files |

### Using the app

1. **Upload the ad (optional).** The AI reads the product, discount, tone and audience. Every field can be edited.
2. **Campaign settings.** Set the product category, discount, campaign type (A / B / C) and target segments.
3. **Run simulation.** You get the chance of success and failure, the expected extra profit with its range, a table by segment, and curves by discount.
4. **Suggestions.** You get better settings, each one tested in the simulator. **Explain in plain words** gives a short summary.

The sidebar holds the store settings: gross margin, campaign length in weeks, and the number of customers who receive the campaign.

---

## Tools

Python · pandas · NumPy · scikit-learn · Streamlit · Ollama with Qwen3-VL (local vision model) · Google Colab · Google Drive

## Limitations and future work

- **Margin:** use real store margins instead of the 25% assumption, which is the biggest assumption behind the profit result.
- **Basket effect:** count the other items a coupon shopper buys. Currently one product is modelled, with no basket effect.
- **Live test:** compare the simulator with a real store campaign in an A/B test.
- **Deployment:** deploy the app for a marketing team and test it on more ads.

---

## Team

| # | Name | Role |
|---|---|---|
| 1 | Bothina Elhaw (team leader) | Project Manager |
| 2 | Haneen Salama | Data / System Analyst |
| 3 | Nusybah Shokr | Data Engineer |
| 4 | Abdullah Elkady | Machine Learning Engineer |
| 5 | Ahmed Khafagy | Simulation & App Developer |
| 6 | Mahmoud Abdelghany | Tester + Media |

## Links

- [Video](https://drive.google.com/file/d/1vp6wQdW60N6awezkYfunpuU21CzQbhTG/view?usp=drive_link)
- [Infographic](https://drive.google.com/file/d/1f0O56NxhWD4M2HK4JBC9nCWPo5HwkTwV/view?usp=sharing)
- [Presentation](https://docs.google.com/presentation/d/15fDbol59i9xmj-1AWFQdCs_byXyS933I/edit?usp=drive_link&rtpof=true&sd=true)
- [Project booklet](https://drive.google.com/file/d/18U-SqUZpWeExz99Z4vHYOXjsE3FzTSJK/view)
- [GitHub](https://github.com/BothinaElhaw/Campaign-Simulation)

## Data source

Dunnhumby, *The Complete Journey*: https://www.dunnhumby.com/source-files/
