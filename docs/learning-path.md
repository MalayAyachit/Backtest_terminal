# STIR trading: strategies to test and a learning path

Volatility and volume figures come from this project's cleaned SOFR data, last 250 trading days to 2026-05-22. Dollar risk amounts are examples for learning, not advice on how much to risk.

`q1` is the first quarterly contract whose three months have not started yet, `q2` the next one, and so on.

## 1. What you can test

### Already tested: no reliable edge

Net of costs, one lot of every structure in the family.

| Family | Style | In sample, bp | Out of sample, bp |
|---|---|---:|---:|
| Outright | Momentum | +1,293 | -264 |
| Outright | Mean reversion | -410 | +22 |
| 3-month calendar | Mean reversion | -563 | -184 |
| 3-month calendar | Momentum | -326 | -110 |
| 12-month calendar | Mean reversion | -478 | -142 |
| 12-month calendar | Momentum | -57 | -74 |
| 3-month fly | Mean reversion | -747 | -181 |
| 3-month fly | Momentum | -766 | -211 |
| 12-month fly | Mean reversion | -15 | -158 |
| 12-month fly | Momentum | +20 | +6 |

Another z-score setting on these families is unlikely to help. A new idea needs a new reason why someone would pay you.

### Testable now with your data

In the order I would do them.

| # | Strategy | Idea | Why it might pay |
|---|---|---|---|
| 1 | Data-release reaction | Trade the move after 07:30 Chicago (CPI, payrolls): does it continue or reverse? | The 07:30 bar moves most. Needs a list of release dates |
| 2 | Fed-meeting positioning | Hold a structure into or out of FOMC days | Hedgers may pay to shed risk before the decision |
| 3 | Carry and roll-down | If the curve does not move, what does a position earn as time passes? | Payment for holding rate risk |
| 4 | Fed funds against SOFR | Trade the gap between the two when it stretches | Both follow the policy rate, so the gap should be more stable than either |
| 5 | PCA-neutral fly | Weight the legs so level and slope cancel out | Trades only the unusual part of the curve |
| 6 | Volatility-scaled momentum | Same signal, smaller size when markets are wild | Steadies risk. It improves sizing, not the signal |
| 7 | Regime filter | Trade momentum only in hiking or cutting cycles | Trends may exist only when the Fed is moving |

Fed funds futures (ZQ) are already in your raw data folder, with 14 monthly contracts. The engine does not load them yet. One basis point is worth USD 41.67 on ZQ and USD 25 on SOFR, so a hedge needs about 5 SOFR lots for every 3 ZQ lots.

### Not testable with this data

- **Order-book strategies, scalping, market making.** Your files hold open, high, low, last and volume every 10 minutes. They have no bids, offers or queue sizes.
- **Options and implied volatility.** These need SOFR option prices.

## 2. Learning path

Move on when you can answer the check without looking.

### Stage 1: the contract

- Price = 100 - rate. A price of 96.25 means 3.75%. **Buying means you think rates will fall.**
- 1 basis point (bp) = 0.01 in price = **USD 25 per lot**.
- The smallest move is 0.005 (USD 12.50). It is 0.0025 (USD 6.25) near expiry; in your data that shows up in `q1`.
- An outright bets on the level of rates, a calendar on the slope, and a fly on the curvature.

**Check:** you buy 4 lots at 96.250 and sell at 96.285. What did you make?
*3.5 bp x 25 x 4 = USD 350, before costs.*

### Stage 2: the order book

An invented example:

| Bid size | Price | Offer size |
|---:|---:|---:|
| | 96.260 | 9,500 |
| | 96.255 | 6,200 |
| 4,800 | 96.250 | |
| 8,100 | 96.245 | |

- **Spread:** 0.5 bp. Buying at the offer and selling straight back at the bid costs USD 12.50 per lot.
- **Taking or resting:** taking 96.255 fills you now and costs the spread. Bidding 96.250 saves it, but you may not fill. You are also most likely to fill when the price is about to fall. That is *adverse selection*.
- **Matching:** CME lists SOFR outrights under an *allocation* algorithm. The first order to set a new best price is filled first, then the rest share in proportion to size. Being early matters less than in a first-come market, and displayed size can overstate real interest.
- **What to watch:** which side refills after being hit, whether size disappears before it trades, and how the book thins out before 07:30 on data days.

**Practice:** watch one contract for 20 minutes a day around 07:30 and 13:00 Chicago. Write down what you expect before each move. CME's free simulator has a USD 100,000 virtual account and prices delayed by 10 minutes. If your firm gives you a trading platform, its simulation mode is better.

**Check:** 6,000 lots are offered at 96.255 and 3,000 trade there, yet 7,000 are now offered. What happened?
*4,000 new lots arrived. Someone is happy to keep selling at that price.*

### Stage 3: volatility

Daily volatility is the size of a normal day. About two days in three stay inside it.

| Structure | Normal day, bp | USD per lot | Worst day, bp |
|---|---:|---:|---:|
| q1 | 2.5 | 62 | 18.0 |
| q2 | 4.2 | 104 | 31.0 |
| q4 | 5.4 | 135 | 31.0 |
| q8 | 4.8 | 120 | 19.0 |
| q1-q2 calendar | 2.1 | 52 | 13.0 |
| q4-q5 calendar | 0.8 | 21 | 3.5 |
| q4-q8 calendar | 2.1 | 52 | 12.0 |
| q3-4-5 fly | 1.0 | 24 | 4.0 |

- The worst day is four to seven times a normal one. A normal bell curve says that should almost never happen.
- Before this window it was worse: on 13 March 2023 the fourth contract moved 78.5 bp, or USD 1,963 per lot.
- The 07:30 bar on `q4` has an average range of 2.0 bp. No other 10-minute bar averages more than 1.3 bp.

**Practice:** open RISK in the terminal and compare the VaR models around March 2023.

### Stage 4: lot sizing

> loss per lot = (stop in bp + round-trip cost in bp) x 25
>
> lots = money you accept losing / loss per lot, rounded down

With USD 1,000 at risk and a stop of two normal days:

| Structure | Stop, bp | Cost, bp | Loss per lot | Lots | Loss on the worst day |
|---|---:|---:|---:|---:|---:|
| q4 | 10.84 | 0.6 | USD 286 | 3 | USD 2,325 |
| q4-q5 calendar | 1.66 | 0.7 | USD 59 | 16 | USD 1,400 |
| q3-4-5 fly | 1.96 | 0.9 | USD 72 | 13 | USD 1,300 |

- **Size by risk, not by lots.** Sixteen calendars and three outrights carry a similar planned loss.
- **A stop is not a guarantee.** Prices can jump past it, so check the worst-day column before trading.
- **Compare size with volume.** `q4` trades about 3,800 lots per 10 minutes in the busy hours and `q12` about 1,100.

**Check:** you risk USD 500 on `q4` with a 6 bp stop. How many lots?
*(6 + 0.6) x 25 = USD 165 per lot, so 3 lots.*

### Stage 5: managing risk

1. **Per trade:** decide the stop and the size before entering.
2. **Per day:** set a loss at which you stop trading.
3. **Across trades:** long `q4` and long `q6` are almost the same bet. Add their risk together.
4. **For shocks:** ask what a 30 bp day would do to everything you hold.
5. **For drawdowns:** SIM and RISK show how long a losing run can last even when a strategy is good.

### Stage 6: put it together

For each idea, write one page before running anything: who is on the other side, the entry, the exit, the stop, the size, and what result would prove you wrong. Then follow the testing steps in the [terminal user guide](terminal-user-guide.pdf).

## 3. A four-week start

| Week | Read | Do |
|---|---|---|
| 1 | Stages 1 and 2 | Watch the book 20 minutes a day. Convert 10 prices to rates and 10 moves to dollars |
| 2 | Stage 3 | Predict each day's range for `q4`, then compare. Read the RISK page |
| 3 | Stage 4 | Size five imaginary trades. Place them in a simulator |
| 4 | Stages 5 and 6 | Write one page on the data-release idea, then test it in sample only |

Keep a journal: the reason, entry, stop, size, result, and whether you followed the plan.

## Sources

- [CME: Three-Month SOFR contract specs](https://cmegroup.com/trading/interest-rates/stir/three-month-sofr_contractSpecs_futures.html)
- [CME: SOFR contract specifications and matching (PDF)](https://www.cmegroup.com/content/dam/cmegroup/education/files/sofr-futures-contract-specifications.pdf)
- [Databento: CME matching algorithms explained](https://databento.com/blog/cme-matching-algorithms-explained)
- [CME rulebook chapter 22: fed funds futures (PDF)](https://www.cmegroup.com/rulebook/CBOT/III/22.pdf)
- [CME trading simulator](https://www.cmegroup.com/education/practice/about-the-trading-simulator)

Exchange rules change. Check the live contract page before trading real money.
