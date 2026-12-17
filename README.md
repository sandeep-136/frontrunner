# Frontrunner

Which Hacker News stories take off? A model is retrained once a day on stories
whose score has already settled, then scores the stories submitted in the last
few hours.

Live: https://sandeep-136.github.io/frontrunner/

## How it works

```
HN search API ──► pipeline.py ──► api/v1/*.json ──► app.js (static, no server)
                  (daily, GitHub Actions)            model/model.joblib
```

**Training data.** Stories submitted 95 to 60 days ago, sampled across that
window in twelve-hour slices (about 9,400 stories, roughly 400 of which reached
100 points). Their scores are settled, so the label is honest: `points >= 100`.

**Features**, all knowable at submission time: title words (TF-IDF, one and two
grams), the submitting domain, whether it is a Show HN or Ask HN post, title
shape (length, numbers, capitals, question marks), the hour and weekday, how
crowded that hour was, and the author's and domain's past hit rate. The history
features are shrunk towards the global rate, so one lucky story does not make an
author look reliable.

**Split.** Strictly by time: the older 80% trains, the newest 20% is held out.
C is chosen on an internal slice of the training data, never on the held-out
set.

**Serving.** The fitted pipeline is committed as `model/model.joblib` and the
day's scores are written to `api/v1/live.json`, so the page is static and the
model is only ever run by the pipeline.

## The numbers, and what they do not mean

Held-out on 2,365 stories: **ROC AUC 0.588**, **average precision 0.064** against
a base rate of 0.043, **Brier 0.046**. The probabilities are calibrated (see the
calibration chart on the model page), which is why they can be read as
percentages rather than as a ranking.

That is a real signal and a modest one. A title, a domain and an hour are not
much to go on, and published attempts at this problem land in the same range. The
model never sees early engagement, so it cannot tell that a story is already
climbing. It was trained on one 35-day stretch and will age. The label is a score
threshold, not a judgement about quality.

The strongest features are the author's and the domain's past hit rate. Among the
things that lower the score: the word "ai" in the title, and Show HN posts.

## Tests

```
python3 -m unittest test_pipeline -v
```

12 tests, no network: domain parsing, title and time features, the label
threshold, shrunk author/domain history, the time split and non-overlapping
sample windows, the calibration table, and a training run on a planted signal
that checks the model separates the two groups and that scoring sorts and keeps
the discussion links.

## Run it locally

```
pip install -r requirements.txt
python3 pipeline.py .          # about 20 seconds, then writes api/v1/*.json
python3 -m http.server 8080    # open http://localhost:8080
```

A project by Sandeep Sagar
