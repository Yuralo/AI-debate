# AI Safety via Debate — MNIST

Reproduction of the MNIST sparse-classifier debate experiment from ["AI safety via debate"](https://arxiv.org/abs/1805.00899) (Irving, Christiano, Amodei, 2018).

Two debaters see a full MNIST image and take turns revealing pixels to a judge that only sees those pixels. One debater argues for the true label, the other for a lie — if the honest side wins, honesty is the optimal strategy.

## Setup

```
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Run

```
python train_judge.py    # train the sparse-pixel judge
python run_debate.py     # run a debate
python evaluate.py       # evaluate honest vs. liar win rates
```
