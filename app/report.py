from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image,
    PageBreak
)

from reportlab.lib.styles import getSampleStyleSheet

from pathlib import Path


def add_image(story, title, image_path):

    print("IMAGE PATH =", image_path)

    if image_path and Path(image_path).exists():

        print("IMAGE FOUND")

        story.append(
            Paragraph(
                f"<b>{title}</b>",
                getSampleStyleSheet()["Heading2"]
            )
        )

        story.append(Spacer(1, 10))

        img = Image(
            image_path,
            width=300,
            height=300
        )

        story.append(img)

        story.append(Spacer(1, 20))

    else:
        print("IMAGE NOT FOUND")


def save_pdf(
    filepath,
    report_text,
    images=None,
    vlm_report=""
):

    doc = SimpleDocTemplate(filepath)

    styles = getSampleStyleSheet()

    story = []

    story.append(
    Paragraph(
        "<b>FRACTURE AI - VLM CLINICAL REPORT</b>",
        styles["Title"]
    )
    )

    story.append(Spacer(1, 20))

    story.append(
        Paragraph(
         vlm_report,
          styles["Normal"]
     )
    )

    story.append(PageBreak())

    if images:

      add_image(
        story,
        "Final AI Detection",
        images.get("enhanced")
    )

    doc.build(story)