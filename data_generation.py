"""Create the reproducible English teaching sample for the Jordan social security project."""

import argparse
import random
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW_FILE = ROOT / "jordan_ss_raw.csv"
NUM_RECORDS = 1100
SEED = 42
START = datetime(2022, 1, 1)
END = datetime(2025, 12, 31)

# Preserve the original 45 comments and 10 prompts to reproduce the supplied sample.
positive_comments = [
    "The social security system in Jordan has improved a lot recently.",
    "I appreciate the pension benefits provided to retired employees.",
    "Great support for workers in the private sector.",
    "The new law protects employee rights effectively.",
    "Social security coverage has expanded significantly.",
    "I finally received my retirement benefits on time, very satisfied.",
    "The government is doing a good job managing the social security fund.",
    "Benefits for women workers have improved under the new regulations.",
    "The online portal for social security is easy to use.",
    "Disability support from social security has been very helpful.",
    "I feel secure knowing my retirement is covered by social security.",
    "The new amendments to the law are fair and balanced.",
    "Monthly pension payments are consistent and reliable.",
    "Social security helped my family during a difficult time.",
    "The extension of coverage to more sectors is a positive step.",
]

negative_comments = [
    "The retirement age increase is unfair to workers who started early.",
    "Pension amounts are too low compared to the cost of living in Jordan.",
    "The private sector is not well covered by social security.",
    "Too much bureaucracy when applying for benefits.",
    "Women are disadvantaged under the current social security law.",
    "The deduction percentage from salary is too high.",
    "Many workers are not registered with social security illegally.",
    "The fund is mismanaged and we don't trust the numbers.",
    "Years of service requirements are too strict for early retirement.",
    "Healthcare benefits linked to social security are inadequate.",
    "The law changes too frequently causing confusion among workers.",
    "Self-employed individuals are excluded from many benefits.",
    "Long waiting times when processing claims is unacceptable.",
    "The system favors public sector workers over private sector.",
    "Inflation has eaten away at the real value of pensions.",
]

neutral_comments = [
    "Social security law in Jordan was established in 1978.",
    "The Jordan Social Security Corporation manages retirement funds.",
    "Contributions are deducted monthly from employee salaries.",
    "Both employer and employee contribute to social security.",
    "The retirement age in Jordan varies by gender and sector.",
    "Social security covers old age, disability, and death benefits.",
    "Voluntary subscription is available for self-employed individuals.",
    "The corporation publishes annual reports on fund performance.",
    "Registration in social security is mandatory for formal employees.",
    "Benefits are calculated based on years of service and salary.",
    "The social security fund invests in various local projects.",
    "There are different tiers of benefits depending on contribution years.",
    "Seasonal workers have special provisions under the law.",
    "The law was amended several times since its establishment.",
    "Social security numbers are issued upon first employment.",
]

post_texts = [
    "What do you think about the recent changes to Jordan's social security law?",
    "Share your experience with Jordan Social Security Corporation.",
    "Is the pension system in Jordan fair for private sector workers?",
    "Discussion: Should the retirement age be lowered in Jordan?",
    "How has social security affected your financial planning?",
    "New amendments to the social security law — your thoughts?",
    "Poll: Are you satisfied with your social security benefits?",
    "Jordan Social Security Fund performance — analysis and discussion.",
    "Women and social security in Jordan — are the laws fair?",
    "Tips for maximizing your social security benefits in Jordan.",
]

sectors = ["Public", "Private", "Semi-Government", "NGO", "Self-Employed"]
genders = ["Male", "Female"]
reaction_types = ["love", "haha", "wow", "sad", "angry"]
governorates = [
    "Amman",
    "Zarqa",
    "Irbid",
    "Aqaba",
    "Mafraq",
    "Karak",
    "Jerash",
    "Ajloun",
    "Madaba",
    "Tafilah",
]
education_levels = ["High School", "Diploma", "Bachelor", "Master", "PhD"]

COMMENTS = {
    "positive": positive_comments,
    "negative": negative_comments,
    "neutral": neutral_comments,
}
LABELS = tuple(COMMENTS)
WEIGHTS = (0.40, 0.35, 0.25)
DOMINANT = {"positive": "love", "negative": "angry", "neutral": "wow"}
REACTIONS = tuple(f"reaction_{kind}" for kind in reaction_types)


def make_record(record_id: int, rng: random.Random) -> dict:
    """Keep the draw order stable so the default seed reproduces the original rows."""
    gender = rng.choice(genders)
    sector = rng.choice(sectors)
    age = rng.randint(22, 65)
    service = rng.randint(1, min(age - 21, 40))
    salary = round(rng.uniform(300, 2500), 2)
    # These rates are simulation parameters only.
    rate = 7.5 if sector == "Private" else 7.0
    education = rng.choice(education_levels)
    governorate = rng.choice(governorates)
    timestamp = START + timedelta(
        days=rng.randint(0, (END - START).days),
        hours=rng.randrange(24),
        minutes=rng.randrange(60),
    )
    post = rng.choice(post_texts)
    label = rng.choices(LABELS, weights=WEIGHTS)[0]
    comment = rng.choice(COMMENTS[label])
    likes = rng.randint(0, 200)
    reactions = {key: rng.randint(0, 5) for key in REACTIONS}
    reactions[f"reaction_{DOMINANT[label]}"] += rng.randint(10, 50)
    return {
        "record_id": record_id,
        "timestamp": timestamp.isoformat(sep=" "),
        "hour_of_day": timestamp.hour,
        "post_text": post,
        "comment_text": comment,
        "comment_length": len(comment.split()),
        # A simulated attribute independent of the plain text.
        "emoji_count": rng.randint(0, 2 if label == "neutral" else 5),
        "sentiment_label": label,
        "likes": likes,
        **reactions,
        "engagement_score": likes + sum(reactions.values()),
        "gender": gender,
        "age": age,
        "governorate": governorate,
        "education_level": education,
        "sector": sector,
        "years_of_service": service,
        "monthly_salary_jod": salary,
        "contribution_pct": rate,
        "monthly_contrib_jod": round(salary * rate / 100, 2),
    }


def generate_data(count: int = NUM_RECORDS, seed: int = SEED) -> pd.DataFrame:
    if count <= 0:
        raise ValueError("Record count must be positive.")
    rng = random.Random(seed)
    return pd.DataFrame(make_record(i, rng) for i in range(1, count + 1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=NUM_RECORDS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output", type=Path, default=RAW_FILE)
    args = parser.parse_args()
    if args.rows <= 0:
        parser.error("--rows must be positive")
    data = generate_data(args.rows, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"Generated {len(data):,} synthetic records with seed {args.seed}.")


if __name__ == "__main__":
    main()
