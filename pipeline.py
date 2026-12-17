"""Frontrunner pipeline.

Trains a model on Hacker News stories whose fate is already settled (created
60-95 days ago, final score known), then scores the stories submitted in the
last few hours and publishes everything the static app needs:

    api/v1/model.json     metrics, calibration, the strongest features, training window
    api/v1/live.json      today's submissions with a probability of taking off
    api/v1/backtest.json  the held-out days: what the model called and what happened
    model/model.joblib    the fitted pipeline, so scoring never retrains
    state/seen.json       stories already scored, so the backtest keeps growing

Data: the public Hacker News search API (hn.algolia.com), no key required.
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

API = "https://hn.algolia.com/api/v1/search_by_date"
HIT_THRESHOLD = 100          # points that count as "took off"
TRAIN_START_DAYS = 95        # window of settled stories used for training
TRAIN_END_DAYS = 60
LIVE_HOURS = 6               # how far back the live set reaches
PIPELINE_VERSION = "1.0.0"
TOP_DOMAINS = 40
MAX_FEATURES = 4000


def fetch_window(start_ts, end_ts, per_page=1000, timeout=30, attempts=3):
    """Every story created in [start_ts, end_ts), newest first."""
    params = {
        "tags": "story",
        "numericFilters": f"created_at_i>{int(start_ts)},created_at_i<{int(end_ts)}",
        "hitsPerPage": str(min(per_page, 1000)),
    }
    url = f"{API}?{urllib.parse.urlencode(params)}"
    last = None
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": f"frontrunner/{PIPELINE_VERSION}"})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
            return payload.get("hits") or [], None
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError) as error:
            last = str(error)
            time.sleep(1.5 * (attempt + 1))
    return [], last


def domain_of(story):
    url = story.get("url") or ""
    if not url:
        return "news.ycombinator.com"          # Ask HN and text posts
    match = re.match(r"https?://([^/]+)", url, re.I)
    if not match:
        return "other"
    host = match.group(1).lower()
    return host[4:] if host.startswith("www.") else host


def title_features(title):
    words = title.split()
    letters = [c for c in title if c.isalpha()]
    return {
        "title_len": len(title),
        "word_count": len(words),
        "has_question": int("?" in title),
        "has_number": int(any(ch.isdigit() for ch in title)),
        "upper_words": sum(1 for w in words if len(w) > 2 and w.isupper()),
        "is_show": int(title.lower().startswith("show hn")),
        "is_ask": int(title.lower().startswith("ask hn")),
        "avg_word_len": (sum(len(w) for w in words) / len(words)) if words else 0.0,
        "digit_ratio": (sum(1 for ch in title if ch.isdigit()) / len(title)) if title else 0.0,
        "exclaim": int("!" in title),
    }


def time_features(created_at_i):
    moment = datetime.fromtimestamp(int(created_at_i), tz=timezone.utc)
    hour = moment.hour + moment.minute / 60.0
    weekday = moment.weekday()
    return {
        "hour_sin": math.sin(2 * math.pi * hour / 24),
        "hour_cos": math.cos(2 * math.pi * hour / 24),
        "dow_sin": math.sin(2 * math.pi * weekday / 7),
        "dow_cos": math.cos(2 * math.pi * weekday / 7),
        "is_weekend": int(weekday >= 5),
    }


def is_hit(story, threshold=HIT_THRESHOLD):
    return int((story.get("points") or 0) >= threshold)


class FeatureBuilder:
    """Everything here is knowable at submission time, plus author history
    computed from the training window only, so the live scores cannot peek."""

    NUMERIC = ["title_len", "word_count", "has_question", "has_number", "upper_words",
               "is_show", "is_ask", "avg_word_len", "digit_ratio", "exclaim",
               "hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_weekend",
               "author_stories", "author_hit_rate", "domain_stories", "domain_hit_rate",
               "hour_competition"]

    def __init__(self):
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=MAX_FEATURES,
                                          sublinear_tf=True, lowercase=True,
                                          stop_words="english", strip_accents="unicode")
        self.domains = []
        self.author_stats = {}
        self.fitted = False

    def fit_metadata(self, stories):
        counts = {}
        for story in stories:
            counts[domain_of(story)] = counts.get(domain_of(story), 0) + 1
        self.domains = [d for d, _ in sorted(counts.items(), key=lambda kv: -kv[1])[:TOP_DOMAINS]]

        global_hits = sum(is_hit(s) for s in stories)
        global_rate = global_hits / max(1, len(stories))
        self.global_rate = global_rate

        # Shrunk towards the global rate: an author with one lucky story should
        # not look like a reliable source, so the estimate needs evidence.
        k = 5.0
        stats = {}
        for story in stories:
            author = (story.get("author") or "").lower()
            entry = stats.setdefault(author, [0, 0])
            entry[0] += 1
            entry[1] += is_hit(story)
        self.author_stats = {a: (n, (h + k * global_rate) / (n + k)) for a, (n, h) in stats.items()}

        domain_stats = {}
        for story in stories:
            domain = domain_of(story)
            entry = domain_stats.setdefault(domain, [0, 0])
            entry[0] += 1
            entry[1] += is_hit(story)
        self.domain_stats = {d: (n, (h + k * global_rate) / (n + k)) for d, (n, h) in domain_stats.items()}

        # How crowded the hour was: a story posted in a busy hour competes for
        # the same front page. Counted from whichever set is being transformed.
        hour_counts = {}
        for story in stories:
            hour_key = int(story.get("created_at_i") or 0) // 3600
            hour_counts[hour_key] = hour_counts.get(hour_key, 0) + 1
        self.hour_counts = hour_counts
        self.median_hour_count = float(np.median(list(hour_counts.values()))) if hour_counts else 1.0
        self.fitted = True
        return self

    def numeric_row(self, story):
        row = title_features(story.get("title") or "")
        row.update(time_features(story.get("created_at_i") or 0))
        author = (story.get("author") or "").lower()
        count, rate = self.author_stats.get(author, (0, self.global_rate))
        row["author_stories"] = math.log1p(count)
        row["author_hit_rate"] = rate
        domain_count, domain_rate = self.domain_stats.get(domain_of(story), (0, self.global_rate))
        row["domain_stories"] = math.log1p(domain_count)
        row["domain_hit_rate"] = domain_rate
        hour_key = int(story.get("created_at_i") or 0) // 3600
        row["hour_competition"] = math.log1p(self.hour_counts.get(hour_key, 0)) - math.log1p(self.median_hour_count)
        return [float(row[name]) for name in self.NUMERIC]

    def domain_row(self, story):
        vector = [0.0] * len(self.domains)
        domain = domain_of(story)
        if domain in self.domains:
            vector[self.domains.index(domain)] = 1.0
        return vector

    def transform(self, stories, fit_text=False):
        titles = [story.get("title") or "" for story in stories]
        text = self.vectorizer.fit_transform(titles) if fit_text else self.vectorizer.transform(titles)
        numeric = csr_matrix(np.array([self.numeric_row(s) for s in stories], dtype=float))
        domains = csr_matrix(np.array([self.domain_row(s) for s in stories], dtype=float))
        return hstack([text, numeric, domains]).tocsr()

    def transform_live(self, stories):
        """Live rows carry no author history of their own yet: the training
        window's author table is all the model is allowed to know. The only
        thing taken from the live batch is how crowded each hour was."""
        previous = self.hour_counts
        counts = {}
        for story in stories:
            hour_key = int(story.get("created_at_i") or 0) // 3600
            counts[hour_key] = counts.get(hour_key, 0) + 1
        self.hour_counts = {**previous, **counts}
        try:
            return self.transform(stories, fit_text=False)
        finally:
            self.hour_counts = previous


def choose_c(ordered_train):
    """Pick C on the last fifth of the training slice; the held-out test set is
    never touched for tuning."""
    cut = int(len(ordered_train) * 0.8)
    inner_train, inner_val = ordered_train[:cut], ordered_train[cut:]
    builder = FeatureBuilder().fit_metadata(inner_train)
    x_train = builder.transform(inner_train, fit_text=True)
    y_train = np.array([is_hit(s) for s in inner_train])
    x_val = builder.transform(inner_val)
    y_val = np.array([is_hit(s) for s in inner_val])
    best_c, best_score = 0.5, -1.0
    for c in (0.1, 0.5, 2.0):
        probe = LogisticRegression(max_iter=2000, class_weight=None, C=c, solver="liblinear")
        probe.fit(x_train, y_train)
        score = roc_auc_score(y_val, probe.predict_proba(x_val)[:, 1])
        if score > best_score:
            best_c, best_score = c, score
    return best_c, round(float(best_score), 4)


def train(train_stories, test_stories, c=0.5):
    builder = FeatureBuilder().fit_metadata(train_stories)
    x_train = builder.transform(train_stories, fit_text=True)
    y_train = np.array([is_hit(s) for s in train_stories])
    x_test = builder.transform(test_stories)
    y_test = np.array([is_hit(s) for s in test_stories])

    model = LogisticRegression(max_iter=2000, class_weight=None, C=c, solver="liblinear")
    model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_test)[:, 1]
    return builder, model, y_test, probabilities


def calibration_table(y_true, probabilities, bins=8):
    """Decile bins by predicted probability: how often did it actually happen."""
    order = np.argsort(probabilities)
    sorted_true = y_true[order]
    sorted_prob = probabilities[order]
    table = []
    for chunk_true, chunk_prob in zip(np.array_split(sorted_true, bins),
                                      np.array_split(sorted_prob, bins)):
        if len(chunk_prob) == 0:
            continue
        table.append({"predicted": round(float(chunk_prob.mean()), 4),
                      "observed": round(float(chunk_true.mean()), 4),
                      "n": int(len(chunk_prob))})
    return table


def evaluate(y_true, probabilities):
    if len(set(y_true.tolist())) < 2:
        return {"note": "the held-out window had a single class, so no metrics are meaningful"}
    return {
        "roc_auc": round(float(roc_auc_score(y_true, probabilities)), 4),
        "average_precision": round(float(average_precision_score(y_true, probabilities)), 4),
        "brier": round(float(brier_score_loss(y_true, probabilities)), 4),
        "base_rate": round(float(y_true.mean()), 4),
        "held_out": int(len(y_true)),
        "calibration": calibration_table(y_true, probabilities),
    }


def top_features(builder, model, limit=8):
    names = list(builder.vectorizer.get_feature_names_out())
    names += FeatureBuilder.NUMERIC
    names += [f"domain:{d}" for d in builder.domains]
    coefficients = model.coef_[0]
    order = np.argsort(coefficients)
    def pack(indices):
        return [{"feature": names[i], "weight": round(float(coefficients[i]), 4)} for i in indices]
    return {"raises": pack(order[::-1][:limit]), "lowers": pack(order[:limit])}


def score_stories(builder, model, stories):
    if not stories:
        return []
    matrix = builder.transform_live(stories)
    probabilities = model.predict_proba(matrix)[:, 1]
    scored = []
    for story, probability in zip(stories, probabilities):
        scored.append({
            "id": str(story.get("objectID")),
            "title": story.get("title") or "",
            "author": story.get("author") or "",
            "domain": domain_of(story),
            "url": story.get("url") or f"https://news.ycombinator.com/item?id={story.get('objectID')}",
            "discussion": f"https://news.ycombinator.com/item?id={story.get('objectID')}",
            "created_at": story.get("created_at"),
            "created_at_i": int(story.get("created_at_i") or 0),
            "points": int(story.get("points") or 0),
            "comments": int(story.get("num_comments") or 0),
            "probability": round(float(probability), 4),
        })
    scored.sort(key=lambda item: item["probability"], reverse=True)
    return scored


def windows(now, days_back_start, days_back_end, width_hours=12, gap_hours=24):
    """Sample the training period instead of paging all of it.

    The API returns at most 1000 stories per request and a 12-hour window holds
    roughly 900, so each window is one request. Windows are spaced 36 hours
    apart: the sample covers every part of the period without overlap, and the
    whole collection is about two dozen requests.
    """
    end = now - timedelta(days=days_back_end)
    start = now - timedelta(days=days_back_start)
    out, cursor = [], start
    while cursor < end:
        out.append((cursor, min(cursor + timedelta(hours=width_hours), end)))
        cursor += timedelta(hours=width_hours + gap_hours)
    return out


def collect(now, fetch=fetch_window, log=print):
    spans = windows(now, TRAIN_START_DAYS, TRAIN_END_DAYS)
    collected, errors = [], []
    for index, (start, end) in enumerate(spans):
        hits, error = fetch(start.timestamp(), end.timestamp())
        if error:
            errors.append({"window": start.date().isoformat(), "error": error})
        collected.extend(hits)
        if log:
            log(f"  {start.date().isoformat()} {start.hour:02d}h -> {len(hits)} stories, {len(collected)} total")
    deduped = {}
    for story in collected:
        key = str(story.get("objectID"))
        if key and story.get("title"):
            deduped[key] = story
    return list(deduped.values()), errors


def split_by_time(stories, test_fraction=0.2):
    ordered = sorted(stories, key=lambda s: int(s.get("created_at_i") or 0))
    cut = int(len(ordered) * (1 - test_fraction))
    return ordered[:cut], ordered[cut:]


def write_json(path, payload):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def load_json(path, fallback):
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        return fallback


def run(now=None, root=".", fetch=fetch_window, log=print):
    import joblib

    now = now or datetime.now(timezone.utc)
    log(f"collecting {TRAIN_START_DAYS}-{TRAIN_END_DAYS} days back")
    stories, errors = collect(now, fetch=fetch, log=log)
    if len(stories) < 200:
        raise SystemExit(f"only {len(stories)} stories collected; not enough to train")

    train_stories, test_stories = split_by_time(stories)
    ordered_train = sorted(train_stories, key=lambda s: int(s.get("created_at_i") or 0))
    chosen_c, validation_auc = choose_c(ordered_train)
    log(f"  chose C={chosen_c} (validation ROC AUC {validation_auc})")
    builder, model, y_test, probabilities = train(train_stories, test_stories, c=chosen_c)
    metrics = evaluate(y_test, probabilities)

    live_hits, live_error = fetch((now - timedelta(hours=LIVE_HOURS)).timestamp(), now.timestamp())
    if live_error:
        errors.append({"window": "live", "error": live_error})
    live = score_stories(builder, model, [s for s in live_hits if s.get("title")])

    seen = load_json(os.path.join(root, "state", "seen.json"), {"scored": {}})
    scored_state = dict(seen.get("scored") or {})
    for item in live:
        scored_state.setdefault(item["id"], {"at": now.isoformat(timespec="seconds"),
                                             "p": item["probability"], "title": item["title"]})

    # backtest: the held-out slice, grouped by the day each story was submitted
    days = {}
    for story, probability, outcome in zip(test_stories, probabilities, y_test):
        day = (story.get("created_at") or "")[:10]
        bucket = days.setdefault(day, {"day": day, "stories": 0, "called": 0, "called_hits": 0, "hits": 0})
        bucket["stories"] += 1
        bucket["hits"] += int(outcome)
        if probability >= 0.5:
            bucket["called"] += 1
            bucket["called_hits"] += int(outcome)
    backtest = {"threshold": 0.5, "days": [days[d] for d in sorted(days) if d][-14:]}

    model_payload = {
        "generated_at": now.isoformat(timespec="seconds"),
        "pipeline_version": PIPELINE_VERSION,
        "source": "Hacker News (hn.algolia.com)",
        "label": f"reached {HIT_THRESHOLD} points",
        "window": {"from": (now - timedelta(days=TRAIN_START_DAYS)).date().isoformat(),
                   "to": (now - timedelta(days=TRAIN_END_DAYS)).date().isoformat()},
        "training": {"stories": len(train_stories), "hits": int(sum(is_hit(s) for s in train_stories))},
        "held_out": {"stories": len(test_stories)},
        "model": {"type": "logistic regression", "C": chosen_c, "validation_roc_auc": validation_auc},
        "metrics": metrics,
        "features": top_features(builder, model),
        "errors": errors,
    }

    os.makedirs(os.path.join(root, "model"), exist_ok=True)
    joblib.dump({"builder": builder, "model": model}, os.path.join(root, "model", "model.joblib"))
    write_json(os.path.join(root, "api", "v1", "model.json"), model_payload)
    write_json(os.path.join(root, "api", "v1", "live.json"),
               {"generated_at": now.isoformat(timespec="seconds"), "window_hours": LIVE_HOURS,
                "threshold": HIT_THRESHOLD, "items": live})
    write_json(os.path.join(root, "api", "v1", "backtest.json"), backtest)
    write_json(os.path.join(root, "state", "seen.json"), {"scored": scored_state})
    return model_payload


def main(argv=None):
    root = (argv or sys.argv[1:] or ["."])[0]
    payload = run(root=root)
    print(json.dumps({"stories": payload["training"]["stories"], "metrics": payload["metrics"]})[:400])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
