"""Validate the synthetic records and compare the generator with TextBlob."""

import re
from collections import Counter

import numpy as np
import pandas as pd
from textblob import TextBlob

from data_generation import LABELS, REACTIONS, sectors

COUNTS = ("likes", *REACTIONS, "emoji_count")
INTEGERS = ("record_id", "age", "years_of_service", *COUNTS)
AMOUNTS = ("monthly_salary_jod", "contribution_pct", "monthly_contrib_jod")
TEXT = (
    "timestamp",
    "post_text",
    "comment_text",
    "sentiment_label",
    "gender",
    "governorate",
    "education_level",
    "sector",
)
REQUIRED = (*TEXT, *INTEGERS, *AMOUNTS)
# Preserve the original column order even if the input was reordered.
RAW_COLUMNS = (
    "record_id",
    "timestamp",
    "hour_of_day",
    "post_text",
    "comment_text",
    "comment_length",
    "emoji_count",
    "sentiment_label",
    "likes",
    *REACTIONS,
    "engagement_score",
    "gender",
    "age",
    "governorate",
    "education_level",
    "sector",
    "years_of_service",
    *AMOUNTS,
)
DERIVED = (
    "day_of_week",
    "month",
    "year",
    "clean_comment",
    "sentiment_score",
    "sentiment_computed",
    "engagement_tier",
    "age_group",
    "label_match",
)
THRESHOLD = 0.05
# Common function words and the topic shared by both sets of comments.
STOP = set(
    "a an the in on of at by for and is are to my it as from has have that been "
    "i we do too when under with this was very much more about all our who "
    "many during over than me social security jordan".split()
)


def clean_text(text: str) -> str:
    """Normalize the English sample without joining words or losing negations."""
    text = re.sub(r"(?:https?://|www\.)\S+|@\w+", " ", text.lower())
    text = text.replace("’", "'").replace("can't", "cannot").replace("won't", "will not")
    text = re.sub(r"n['’]t\b", " not", text)
    return " ".join(re.findall(r"[a-z]+", text))


def label_from_score(score: float) -> str:
    if score > THRESHOLD:
        return "positive"
    if score < -THRESHOLD:
        return "negative"
    return "neutral"


def _reject(mask: pd.Series, field: str) -> None:
    if mask.any():
        rows = ", ".join(map(str, mask.index[mask][:5] + 2))
        raise ValueError(f"Invalid {field} at CSV row(s) {rows}.")


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep separate draws of a template. Reject conflicting IDs and malformed data."""
    if raw.empty:
        raise ValueError("No data rows in the input.")
    missing = sorted(set(REQUIRED) - set(raw.columns))
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    unexpected = sorted(set(raw.columns) - set(RAW_COLUMNS) - set(DERIVED))
    if unexpected:
        raise ValueError("Unexpected columns: " + ", ".join(unexpected))
    df = raw.reset_index(drop=True).drop_duplicates().copy()
    for field in TEXT:
        df[field] = df[field].astype("string").str.strip()
        _reject(df[field].isna() | df[field].eq(""), field)
    for field in (*INTEGERS, *AMOUNTS):
        values = pd.to_numeric(df[field], errors="coerce")
        invalid = ~np.isfinite(values) | (values < 0) | values.isna()
        if field in INTEGERS:
            invalid |= values % 1 != 0
        _reject(invalid, field)
        df[field] = values.astype("int64" if field in INTEGERS else "float64")

    _reject((df.record_id < 1) | df.record_id.duplicated(keep=False), "record_id")
    _reject(~df.sentiment_label.isin(LABELS), "sentiment_label")
    _reject(~df.sector.isin(sectors), "sector")
    _reject(~df.age.between(22, 65), "age")
    _reject(
        ~df.years_of_service.between(1, 40) | (df.years_of_service > df.age - 21),
        "years_of_service",
    )
    _reject(df.contribution_pct > 100, "contribution_pct")
    expected = df.monthly_salary_jod * df.contribution_pct / 100
    _reject((df.monthly_contrib_jod - expected).abs() > 0.00500001, "monthly_contrib_jod")

    stamp = pd.to_datetime(df.timestamp, format="%Y-%m-%d %H:%M:%S", errors="coerce")
    _reject(stamp.isna(), "timestamp")
    df["timestamp"] = stamp
    df["hour_of_day"] = stamp.dt.hour
    df["day_of_week"] = stamp.dt.day_name()
    df["month"] = stamp.dt.month_name()
    df["year"] = stamp.dt.year
    df["comment_length"] = df.comment_text.str.split().str.len()
    df["clean_comment"] = df.comment_text.map(clean_text)
    _reject(df.clean_comment.eq(""), "English comment_text")
    # Score distinct texts once, then restore their original frequencies.
    scores = {text: TextBlob(text).sentiment.polarity for text in df.clean_comment.unique()}
    df["sentiment_score"] = df.clean_comment.map(scores)
    df["sentiment_computed"] = df.sentiment_score.map(label_from_score)
    df["engagement_score"] = df[["likes", *REACTIONS]].sum(axis=1)
    df["engagement_tier"] = pd.cut(
        df.engagement_score, [0, 75, 150, np.inf], labels=["Low", "Medium", "High"], right=False
    )
    df["age_group"] = pd.cut(
        df.age, [0, 30, 40, 50, np.inf], labels=["Under 30", "30-39", "40-49", "50+"], right=False
    )
    df["label_match"] = df.sentiment_label.eq(df.sentiment_computed).astype(int)
    return df[[*RAW_COLUMNS, *DERIVED]].reset_index(drop=True)


def comparison(df: pd.DataFrame) -> pd.DataFrame:
    table = pd.crosstab(df.sentiment_label, df.sentiment_computed)
    return table.reindex(index=LABELS, columns=LABELS, fill_value=0)


def frequencies(df: pd.DataFrame, label: str) -> Counter:
    texts = df.loc[df.sentiment_label == label, "clean_comment"]
    return Counter(w for line in texts for w in line.split() if len(w) > 2 and w not in STOP)


def time_counts(df: pd.DataFrame, by_hour: bool = False) -> pd.DataFrame:
    groups = df.hour_of_day if by_hour else df.timestamp.dt.to_period("M")
    index = range(24) if by_hour else pd.period_range(groups.min(), groups.max(), freq="M")
    counts = pd.crosstab(groups, df.sentiment_label)
    return counts.reindex(index=index, columns=LABELS, fill_value=0)
