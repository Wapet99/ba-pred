from io import BytesIO
from PIL import Image as PILImage
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Image as RLImage, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from inference.gradCAM import overlay_heatmap

# Helper function to store PIL Image in buffer for use in reportlab functions
def pil_to_rl_image(pil_image, width=200, height=200):
    buffer = BytesIO()
    pil_image.save(buffer, format='PNG')
    buffer.seek(0)
    return RLImage(buffer, width, height)


def generate_report(output_path, image, prediction, heatmap: None, name):
    # Generate and save a PDF report of prediction
    doc = SimpleDocTemplate(output_path, pagesize=A4)
    styles = getSampleStyleSheet()
    report = [Paragraph(f"Prediction Report: {name}", styles['Title']), Spacer(1, 12)]

    report.append(Paragraph("Original Image", styles["Heading2"]))
    report.append(pil_to_rl_image(image))

    report.append(Paragraph("Prediction Results", styles["Heading2"]))
    report.append(Paragraph(prediction, styles["BodyText"]))

    if heatmap is not None:
        overlay = overlay_heatmap(heatmap, image)
        im = PILImage.fromarray(overlay)
        report.append(Paragraph("Attention Heatmap", styles["Heading2"]))
        report.append(pil_to_rl_image(im))

    doc.build(report)
