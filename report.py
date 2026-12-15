"""Build an anonymous Word report from the same records and images as the workbook."""

from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from analysis import THRESHOLD, comparison, frequencies, time_counts
from data_generation import LABELS, REACTIONS

NAVY = "183550"
TEAL = "006D64"
MUTED = "475F73"


def setup():
    doc = Document()
    props = doc.core_properties
    props.author = props.last_modified_by = props.comments = ""
    props.title = "Sentiment and engagement in simulated comments on Jordanian social security"
    props.subject = "Mutah University / Data Analysis / 2025–2026"
    section = doc.sections[0]
    section.page_width = Inches(8.27)
    section.page_height = Inches(11.69)
    section.left_margin = section.right_margin = Inches(0.85)
    section.top_margin = Inches(0.80)
    section.bottom_margin = Inches(0.77)
    section.footer_distance = Inches(0.39)
    for name, size, color in [
        ("Normal", 11.5, NAVY),
        ("Title", 25, "000000"),
        ("Heading 1", 22, NAVY),
        ("Heading 2", 15, TEAL),
    ]:
        style = doc.styles[name]
        style.font.name = "Calibri"
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor.from_string(color)
        style.font.bold = name != "Normal"
        style.paragraph_format.space_before = Pt(8 if name == "Heading 2" else 0)
        style.paragraph_format.space_after = Pt(7)
        style.paragraph_format.line_spacing = 1.14 if name == "Normal" else 1.04
        for border in style.element.xpath("./w:pPr/w:pBdr"):
            border.getparent().remove(border)
    footer = section.footer.paragraphs[0]
    footer.style = doc.styles["Normal"]
    footer.paragraph_format.tab_stops.add_tab_stop(Inches(5.95))
    footer.paragraph_format.space_after = Pt(0)
    run = footer.add_run("Mutah University     /     Data Analysis     /     2025–2026\t")
    run.font.size = Pt(9)
    run.font.color.rgb = RGBColor.from_string(MUTED)
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)
    return doc


def note(doc, text, *, emphasis=False):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run(text)
    run.font.name = "Calibri"
    run.font.bold = emphasis
    run.font.size = Pt(10.5)
    run.font.color.rgb = RGBColor.from_string(TEAL if emphasis else MUTED)


def section(doc, tag, title):
    doc.add_page_break()
    note(doc, tag, emphasis=True)
    doc.add_heading(title, level=1)


def figure(doc, path, description):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(5)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.0
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    picture = p.add_run().add_picture(str(path), width=Inches(6.55))
    picture._inline.docPr.set("descr", description)


def table(doc, rows, widths, *, diagonal=False):
    grid = doc.add_table(rows=0, cols=len(widths))
    grid.autofit = False
    for col, width in zip(grid.columns, widths, strict=True):
        col.width = Inches(width)
    for i, row in enumerate(rows):
        cells = grid.add_row().cells
        for j, (cell, text, width) in enumerate(zip(cells, row, widths, strict=True)):
            cell.width = Inches(width)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            match = diagonal and i == j and 1 <= i <= 3
            fill = NAVY if not i else ("D6EEE9" if match else ("EFF4F8" if i % 2 else "F8FAFB"))
            shading = OxmlElement("w:shd")
            shading.set(qn("w:fill"), fill)
            cell._tc.get_or_add_tcPr().append(shading)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(4.5)
            p.paragraph_format.space_after = Pt(4.5)
            p.paragraph_format.line_spacing = 1.0
            if diagonal and j:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(str(text))
            run.font.size = Pt(10.5)
            run.bold = not i or not j or match
            run.font.color.rgb = RGBColor.from_string("FFFFFF" if not i else NAVY)


def overview(doc, df, removed, chart):
    note(
        doc,
        "Mutah University    /    Faculty of Information Technology    /    Computer Science",
        emphasis=True,
    )
    doc.add_paragraph(
        "Sentiment and engagement in comments on Jordanian social security", style="Title"
    )
    note(doc, "تحليل المشاعر والتفاعل في تعليقات افتراضية حول الضمان الاجتماعي الأردني")
    n = len(df)
    matches = int(df.label_match.sum())
    doc.add_paragraph(
        f"How well does a text analysis tool recover the sentiment assigned to a simulated comment? "
        f"TextBlob matched the assigned label in {matches:,} of {n:,} cases ({matches / n:.1%}). "
        "The comparison reveals which phrases the tool handles poorly. The sample cannot "
        "measure public opinion in Jordan."
    )
    doc.add_heading("How the sample was built", level=2)
    doc.add_paragraph(
        "The Python generator draws a label with probabilities of 40% positive, 35% negative "
        "and 25% neutral. It then picks a matching English comment. A separate draw supplies "
        "the discussion prompt. Repeated wording is expected."
    )
    table(
        doc,
        [
            ("Sample characteristics", "Observed in this run"),
            ("Date range", f"{df.timestamp.min():%d %b %Y} to {df.timestamp.max():%d %b %Y}"),
            (
                "Distinct texts",
                f"{df.comment_text.nunique():,} comments and {df.post_text.nunique():,} prompts",
            ),
            ("Records retained", f"{n:,} unique IDs and {removed:,} exact duplicates removed"),
            ("Mean engagement", f"{df.engagement_score.mean():.1f} interactions per comment"),
        ],
        [2.45, 4.10],
    )
    figure(doc, chart, "Counts and proportions of the three labels assigned by the generator.")
    doc.add_heading("Data quality checks", level=2)
    doc.add_paragraph(
        "The pipeline checks dates, IDs, required fields, ages, service years and contribution amounts. "
        "It recalculates the hour, word count and engagement score from their source fields. "
        "Each row keeps both its original label and the label inferred from its text."
    )
    note(
        doc, "Final project report     /     Data Analysis course     /     Academic year 2025–2026"
    )


def classification(doc, df, chart):
    section(doc, "02     /     TEXT ANALYSIS", "Where TextBlob disagrees")
    doc.add_paragraph(
        "The cleaner removes links and mentions, separates words at punctuation and keeps "
        f"negation. TextBlob scores each distinct cleaned comment once. Scores above {THRESHOLD} "
        f"are positive and scores below −{THRESHOLD} are negative. Both boundaries count as neutral."
    )
    doc.add_heading("Assigned labels and TextBlob predictions", level=2)
    note(
        doc,
        "Read across each generated label to see TextBlob’s predictions. Shaded cells show matches.",
    )
    matrix = comparison(df)
    rows = [["Generated label", "Positive", "Negative", "Neutral", "Match rate"]]
    for label in LABELS:
        row = matrix.loc[label]
        total = row.sum()
        rate = f"{row[label] / total:.1%}" if total else "—"
        rows.append([label.title(), *[f"{n:,}" for n in row], rate])
    table(doc, rows, [1.65, 1.14, 1.14, 1.14, 1.48], diagonal=True)
    unique = df.drop_duplicates("comment_text")
    neg = matrix.loc["negative"]
    if neg.sum():
        p = doc.add_paragraph(
            f"Of the {neg.sum():,} negative comments, TextBlob classified {neg.negative:,} "
            f"as negative, {neg.neutral:,} as neutral and {neg.positive:,} as positive. "
            "The overall match rate alone hides these differences."
        )
        p.paragraph_format.space_before = Pt(9)
    doc.add_paragraph(
        f"Giving each distinct text equal weight, TextBlob matched {unique.label_match.sum():,} "
        f"of {len(unique):,} labels ({unique.label_match.mean():.1%}). A phrase repeated many "
        "times can otherwise dominate the result."
    )
    misses = df[df.label_match == 0]
    if not misses.empty:
        example, given, predicted = (
            misses.groupby(["comment_text", "sentiment_label", "sentiment_computed"])
            .size()
            .idxmax()
        )
        doc.add_paragraph(
            f"One example was “{example}” The generator marked it {given}, "
            f"while TextBlob marked it {predicted}."
        )
    figure(doc, chart, "Separate word clouds for positive and negative generated labels.")
    common = []
    for label in LABELS[:2]:
        top = frequencies(df, label).most_common(2)
        if top:
            common.append(
                label + " comments include " + " and ".join(f"“{word}” ({n:,})" for word, n in top)
            )
    if common:
        text = ". ".join(item[0].upper() + item[1:] for item in common)
        note(doc, text + ". Counts include repetitions. Word sizes are relative within each group.")


def timing(doc, df, monthly_chart, hourly_chart):
    section(doc, "03     /     TIMING", "Activity by month and hour")
    monthly = time_counts(df).sum(axis=1)
    doc.add_paragraph(
        f"The sample spans {len(monthly):,} calendar months. Monthly totals range from "
        f"{monthly.min():,} to {monthly.max():,} comments. The three panels use the same scale "
        "so changes in volume are directly comparable."
    )
    figure(doc, monthly_chart, "Monthly counts by assigned sentiment, including empty months.")
    hours = time_counts(df, by_hour=True)
    values = hours.sum(axis=1)
    peak = values[values == values.max()].index
    times = " and ".join(f"{x:02d}:00" for x in peak)
    text = (
        f"The highest hourly count was {values.max():,} at {times}."
        if len(peak) <= 3
        else f"{len(peak)} hours tied for the highest count of {values.max():,}."
    )
    negative = hours.negative
    if negative.sum():
        text += (
            f" For negative comments alone, the peak was {negative.max():,} at "
            f"{negative.idxmax():02d}:00."
        )
    doc.add_paragraph(text)
    figure(
        doc,
        hourly_chart,
        "Hourly counts for positive, negative and neutral comments with column totals.",
    )
    note(
        doc,
        f"Each column combines the same hour across all dates. The mean across the 24 hours "
        f"is {len(df) / 24:.1f} comments per column. Darker blue indicates a larger count.",
    )
    doc.add_heading("Why the peaks vary", level=2)
    doc.add_paragraph(
        "The generator draws timestamps independently of sentiment. Each hour has the same "
        "chance of being selected. Peaks can move when the random seed changes, so these data "
        "cannot establish the best posting time or a response to policy changes."
    )


def interactions(doc, df, reaction_chart, sector_chart):
    section(doc, "04     /     ENGAGEMENT", "What the interaction counts measure")
    totals = df[list(REACTIONS)].sum()
    doc.add_paragraph(
        f"Each engagement score adds likes and five reaction counts. The sample contains "
        f"{df.likes.sum():,} likes and {totals.sum():,} other reactions, for a total of "
        f"{df.engagement_score.sum():,} interactions."
    )
    figure(doc, reaction_chart, "Total reactions by type, excluding likes.")
    doc.add_paragraph(
        "The generator adds 10 to 50 reactions to one category per comment. It boosts Love "
        "for positive labels, Angry for negative labels and Wow for neutral labels. This rule "
        "explains the association between reactions and sentiment."
    )
    figure(doc, sector_chart, "Mean likes plus reactions for each sector and assigned sentiment.")
    groups = df.groupby("sector").engagement_score.agg(["mean", "size"])
    high, low = groups["mean"].idxmax(), groups["mean"].idxmin()
    if len(groups) > 1:
        doc.add_paragraph(
            f"Across all labels, {high} averaged {groups.loc[high, 'mean']:.1f} interactions "
            f"({groups.loc[high, 'size']:,} comments) and {low} averaged {groups.loc[low, 'mean']:.1f} "
            f"({groups.loc[low, 'size']:,} comments). The generator assigns sectors independently "
            "of engagement, so this gap reflects sampling variation."
        )
    doc.add_heading("What a real study would need", level=2)
    doc.add_paragraph(
        "A follow-up study would need a documented sampling plan, permission to use the comments "
        "and independent human labels. Testing on real Arabic, English and mixed-language "
        "comments would show how well the method handles local expressions."
    )


def write_report(
    df: pd.DataFrame,
    removed: int,
    charts: list[Path],
    output: Path,
    evaluation: dict,
    correlations: pd.DataFrame,
) -> None:
    doc = setup()
    overview(doc, df, removed, charts[0])
    classification(doc, df, charts[4])
    timing(doc, df, charts[2], charts[3])
    interactions(doc, df, charts[1], charts[5])
    advanced(doc, evaluation, correlations)
    doc.save(output)


def advanced(doc, evaluation, corr):
    section(doc, "05     /     MODEL EVALUATION", "How the models handle new comments")
    doc.add_paragraph(
        f"We trained separate classifiers for each language using {evaluation['en']['training']} "
        f"distinct English templates and {evaluation['ar']['training']} Arabic examples, including "
        "Jordanian expressions. Each test has 36 new comments, with 12 per sentiment. We checked "
        "for exact matches after normalization and built the vocabulary from training texts only."
    )
    doc.add_paragraph(
        "Multinomial Naive Bayes learns how often words and adjacent word pairs occur in each "
        "class. The nearest-centroid classifier also considers three-character sequences. "
        "It uses TF-IDF weights to compare a comment with the average text vector for each class."
    )
    rows = [["Language", "Method", "Matches", "Accuracy", "Macro F1"]]
    for lang, name in [("en", "English"), ("ar", "Arabic")]:
        for key, scores in evaluation[lang]["scores"].items():
            method = {"NB": "Naive Bayes", "TFIDF": "TF-IDF centroid", "TextBlob": "TextBlob"}[key]
            rows.append(
                [
                    name,
                    method,
                    f"{scores['correct']} of {scores['n']}",
                    f"{scores['accuracy']:.1%}",
                    f"{scores['macro_f1']:.3f}",
                ]
            )
    table(doc, rows, [1.06, 1.72, 1.18, 1.23, 1.36])
    note(
        doc,
        "Macro F1 gives the three classes equal weight. We counted abstentions as errors. "
        "The English comparison also includes TextBlob with the original polarity thresholds.",
    )
    doc.add_heading("How to read the scores", level=2)
    doc.add_paragraph(
        "These test texts and their labels were written for this exercise. A single answer changes "
        "accuracy by about 2.8 percentage points. Differences across languages also reflect different "
        "training and test sets. The original agreement rate on repeated English comments answers a "
        "separate question."
    )
    doc.add_heading("Age, monthly salary and engagement", level=2)
    pairs = [
        ("age", "monthly_salary_jod", "Age and monthly salary"),
        ("age", "engagement_score", "Age and engagement"),
        ("monthly_salary_jod", "engagement_score", "Monthly salary and engagement"),
    ]
    values = [corr.loc[i, j] for i, j, _ in pairs]
    table(
        doc,
        [["Variable pair", "Pearson correlation"]]
        + [
            [name, f"{value:.3f}" if pd.notna(value) else "Unavailable"]
            for (_, _, name), value in zip(pairs, values, strict=True)
        ],
        [4.42, 2.13],
    )
    if all(pd.notna(v) and abs(v) < 0.1 for v in values):
        note(
            doc,
            "All three coefficients are close to zero in this sample. The simulation shows little "
            "linear association between these variables.",
        )
    else:
        note(
            doc,
            "Coefficients require at least three observations and two varying measures. "
            "Associations in simulated data cannot establish causation.",
        )
