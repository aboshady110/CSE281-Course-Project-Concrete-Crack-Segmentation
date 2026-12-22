"""Build the final technical report from recorded experiment outputs.

Install report/requirements.txt and run from the repository root.
"""
import csv
import json
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments/results/final"
OUT = ROOT / "report/CSE281_Final_Report.pdf"
URL = "https://github.com/aboshady110/CSE281-Course-Project-Concrete-Crack-Segmentation"
W, H = A4
BLUE = colors.HexColor("#17365a")
TEAL = colors.HexColor("#087f83")
STYLE = ParagraphStyle("body", fontName="Helvetica", fontSize=10.5, leading=15,
                       textColor=colors.HexColor("#233348"), alignment=TA_LEFT)


def read_csv(path):
    """Read recorded experiment rows."""
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class Report:
    """Place text, tables and figures within consistent page margins."""

    def __init__(self, path):
        self.pdf = canvas.Canvas(str(path), pagesize=A4)
        self.page = 0
        self.y = 0

    def start(self, title):
        if self.page:
            self.pdf.showPage()
        self.page += 1
        self.pdf.setFillColor(BLUE)
        self.pdf.rect(0, H - 54, W, 54, fill=1, stroke=0)
        self.pdf.setFont("Helvetica-Bold", 13)
        self.pdf.setFillColor(colors.white)
        self.pdf.drawString(42, H - 33, "CSE281  /  Digital Image Processing")
        self.pdf.setFillColor(BLUE)
        self.pdf.setFont("Helvetica-Bold", 20)
        self.pdf.drawString(42, H - 92, title)
        self.pdf.setFillColor(TEAL)
        self.pdf.setFont("Helvetica", 9)
        self.pdf.drawRightString(W - 42, 26, f"Concrete Crack Segmentation  |  {self.page}")
        self.y = H - 115

    def text(self, text, size=10.5):
        style = ParagraphStyle("p", parent=STYLE, fontSize=size, leading=size * 1.42)
        paragraph = Paragraph(text, style)
        _, height = paragraph.wrap(W - 84, H)
        self.y -= height
        if self.y < 43:
            raise ValueError(f"Page {self.page} overflow")
        paragraph.drawOn(self.pdf, 42, self.y)
        self.y -= 9

    def heading(self, text):
        self.y -= 3
        self.pdf.setFont("Helvetica-Bold", 12)
        self.pdf.setFillColor(TEAL)
        self.pdf.drawString(42, self.y - 12, text)
        self.y -= 23

    def image(self, path, height, caption):
        image = ImageReader(str(path))
        iw, ih = image.getSize()
        width = min(W - 84, height * iw / ih)
        actual_height = width * ih / iw
        self.y -= actual_height
        if self.y < 43:
            raise ValueError(f"Figure overflow on page {self.page}")
        self.pdf.drawImage(image, (W - width) / 2, self.y, width, actual_height)
        self.y -= 8
        self.text(caption, 9)


def main():
    """Render the report only after final evaluation and failure review exist."""
    summary = json.loads((RESULTS / "summary.json").read_text())
    config = json.loads((ROOT / "configs/final.json").read_text())
    log = read_csv(ROOT / "experiments/milestone4_log.csv")
    failures = read_csv(RESULTS / "failure_review.csv")
    resolution = read_csv(ROOT / "experiments/results/analysis/resolution.csv")
    if not failures or any(not row["failure_category"] for row in failures):
        raise ValueError("Complete the failure review before building the report")
    report = Report(OUT)
    r = report
    r.start("Concrete Crack Segmentation")
    r.heading("Abstract")
    r.text("Alamein International University  |  Faculty of Computer Science &amp; Engineering")
    r.text("A classical image-processing pipeline for concrete inspection photographs. "
           "The system returns a binary crack mask, cracked-area fraction and connected-object "
           "measurements. Missing a crack can delay inspection, while false positives increase "
           "manual review. Pixel intersection over union (IoU) measures overlap directly.")
    final = summary["pipelines"][config["pipeline"]]
    r.text(f"The frozen pipeline achieved mean held-out IoU {final['mean_iou']:.4f} "
           f"with standard deviation {final['std_iou']:.4f} across "
           f"{summary['test_images']} images. Results describe the course dataset and "
           "do not establish suitability for structural safety decisions.")
    r.heading("Repository")
    r.text(f'<link href="{URL}" color="#087f83">{URL}</link>', 9)
    r.heading("Team")
    r.text("Ahmed Abdelrahman  |  Mohamed Tamer  |  Yousef Walled  |  "
           "Omar Ashraf Elsaed  |  Mohamed Hosny")
    r.start("1. Problem and dataset")
    r.text("The input is an RGB concrete photograph. The pipeline converts it to 8-bit "
           "grayscale and resizes it to 512 x 512. Outputs are a 0/1 mask, area fraction, "
           "component areas and bounding boxes. IoU is intersection divided by union. "
           "Empty-mask handling follows src/metrics.py.")
    r.text("Özgenel's Concrete Crack Segmentation Dataset contains 458 photographs with "
           "pixel annotations. The published Dataset Ninja representation was converted "
           "from Supervisely bitmaps to binary masks. Images and masks were resized with "
           "area and nearest-neighbour interpolation respectively. The original archive "
           "is excluded from version control.")
    r.text("A fixed seed of 42 partitions 321 development and 137 held-out images. "
           "All parameter selection uses the development partition. Test images are "
           "reserved for evaluation after the configuration is frozen.")
    r.heading("Dataset source")
    r.text("Özgenel, Ç. F. (2019). Concrete Crack Segmentation Dataset, V1. "
           "Mendeley Data. DOI 10.17632/jwsn7tfbrp.1. CC BY 4.0.")
    r.start("2. Image analysis")
    r.image(ROOT / "experiments/results/analysis/low_contrast.png", 245,
            "Figure 1. Low-contrast development image, mask, histogram and frequency spectra.")
    r.text("The histogram describes intensity spread. The centred log spectrum shows "
           "spatial frequency content. Low-pass filtering suppresses high frequencies, "
           "including thin crack detail. Local thresholding addresses uneven lighting; "
           "morphology joins short gaps and removes small components.")
    diagnostics = json.loads((ROOT / "experiments/results/analysis/development_diagnostics.json").read_text())
    med = diagnostics["median"]
    r.text(f"Across {diagnostics['images']} development images, the median original size was "
           f"{med['original_width']:.0f} x {med['original_height']:.0f}; source dtype: "
           f"{', '.join(diagnostics['original_dtypes'])}. Median grayscale range was "
           f"{med['gray_min']:.0f}-{med['gray_max']:.0f}, with {med['gray_levels']:.0f} occupied levels.", 9)
    r.text(f"The median 4 x 4 tile-mean range was {med['tile_mean_range']:.1f} intensity units, "
           f"supporting local thresholding. Median absolute high-pass residual was "
           f"{med['highpass_residual_mad']:.2f}; it includes texture and crack edges as well as noise. "
           "These proxies motivate smoothing and robustness tests, with care around fine cracks.", 9)
    r.heading("Resolution and quantization")
    for study in ("resolution", "gray_levels"):
        rows = [x for x in resolution if x["study"] == study]
        best = max(float(x["mean_iou"]) for x in rows)
        acceptable = [int(x["setting"]) for x in rows if float(x["mean_iou"]) >= .9 * best]
        r.text(f"{study.replace('_', ' ').title()}: " +
               ", ".join(f"{x['setting']}  to  {float(x['mean_iou']):.3f}" for x in rows) +
               f". Lowest setting within 90% of the best measured mean: {min(acceptable)}.")
    r.start("3. Pipeline design")
    r.text("Pipeline A applies percentile contrast stretching, gamma correction and Otsu "
           "thresholding. Pipeline B applies gamma correction, Gaussian smoothing and "
           "local thresholding. Pipeline C adds closing, hole filling and small-object removal. The selected variant applies a Butterworth low-pass filter before gamma correction.")
    r.heading("Frozen configuration")
    r.text(f"Selected pipeline: {escape(config['pipeline'])}. "
           f"Parameters: {escape(json.dumps(config['parameters'], sort_keys=True))}", 9)
    r.text("Stages pass uint8 grayscale values in 0-255 until thresholding produces "
           "uint8 values in 0-1. The default smoothing kernel uses reflection; the "
           "adaptive threshold uses replicated borders. Binary dilation uses zero "
           "outside the image and erosion uses one. Four-connected background holes "
           "are filled, and eight-connected foreground components are measured.")
    r.heading("Worked example")
    r.text("A 3 x 3 patch with values 0 through 8 has mean 4. A normalized box kernel "
           "therefore returns 4 at the centre. For masks A={1,2,3} and B={2,3,4}, "
           "IoU = 2/4 = 0.5. A 3 x 3 kernel with stride 1 and padding 1 preserves "
           "a 3 x 3 input size by (N - F + 2P)/S + 1.")
    r.start("4. Development experiments")
    r.image(ROOT / "experiments/development_comparison.png", 260,
            "Figure 2. Mean development IoU for baselines, pipeline families and Butterworth cutoffs.")
    r.text("The fixed threshold and Otsu-plus-opening baselines were evaluated "
           "alongside A, B and C. One-factor comparisons varied smoothing size, "
           "threshold method, structuring-element shape and size, and threshold offset. "
           "Ablations disabled gamma, hole filling or component removal.")
    r.text("The experiment table records run identifiers, timestamps, parameters, "
           "seed, elapsed time and mean and standard deviation of IoU. Selection "
           "uses the highest mean development IoU among eligible configurations.")
    selected = [x for x in log if x["stage"] in ("baseline", "comparison")]
    r.text("Table 1. " + "; ".join(f"{x['method']}: {float(x['dev_mean_iou']):.4f}"
                                  for x in selected), 9)
    r.text("The unfiltered C reference scored 0.1058. Adding a second-order "
           "Butterworth low-pass filter at cutoff 40 yielded 0.4209 on the full "
           "development split. Cutoffs 10 and 20 yielded 0.0000 and 0.1335 "
           "respectively. The selected configuration was frozen before testing.")
    final_ablations = [x for x in read_csv(ROOT / "experiments/milestone5_log.csv")
                       if x["stage"] == "final_ablation"]
    r.heading("Post-freeze sensitivity study")
    r.text("Table 2. Each change uses the same 321 development images. " +
           "; ".join(f"{escape(x['method'].replace('_', ' '))}: "
                     f"{float(x['dev_mean_iou']):.4f}" for x in final_ablations) + ".", 9)
    r.text("Removing gamma improved development IoU in this sensitivity study. "
           "The recorded frozen configuration and its held-out results are retained "
           "for traceability. A future selection should validate this variant on new data.", 9)
    r.start("5. Robustness and restoration")
    r.text("The frozen configuration was evaluated on a fixed development subset under "
           "Gaussian, salt-and-pepper, speckle and Poisson noise at levels 0.05, 0.10 "
           "and 0.15 with seeds 0, 1 and 2. Per-run mean and standard deviation "
           "are recorded in milestone4_log.csv. Noise seeds are offset by image index.")
    noise = [x for x in log if x["stage"] == "noise_subset"]
    for kind in ("gaussian", "salt_pepper", "speckle", "poisson"):
        values = [float(x["dev_mean_iou"]) for x in noise if x["method"] == kind]
        r.text(f"{kind.replace('_', ' ').title()}: mean of nine run means "
               f"{sum(values)/len(values):.4f}.")
    r.image(ROOT / "experiments/restoration_psnr.png", 210,
            "Figure 3. Mean PSNR by restoration filter, noise type and level.")
    r.text("Restoration comparisons use clean development images as references. "
           "MSE is the average squared pixel error and PSNR = 10 log10(255^2/MSE). "
           "The restoration study uses 16 development images, with results in restoration_study.csv and timings in milestone4_log.csv.")
    r.start("6. Held-out evaluation")
    r.heading("Table 3. Test-set results")
    for name, values in summary["pipelines"].items():
        r.text(f"{name}: mean IoU {values['mean_iou']:.4f}, "
               f"SD {values['std_iou']:.4f}, mean time "
               f"{values['mean_processing_seconds']:.3f} s/image. "
               f"Best {escape(values['best']['image'])} "
               f"({values['best']['iou']:.4f}); worst "
               f"{escape(values['worst']['image'])} ({values['worst']['iou']:.4f}).")
    r.image(RESULTS / "iou_distribution.png", 240,
            "Figure 4. Held-out IoU distributions for the baselines and final pipeline.")
    r.text("Per-image measurements and stage timings are saved in per_image.csv. "
           "Runtime includes the segmentation call; loading and plotting are excluded.")
    r.start("7. Failure analysis")
    counts = {}
    for row in failures:
        key = row["failure_category"]
        counts[key] = counts.get(key, 0) + 1
    r.text(f"The {len(failures)} lowest-scoring cases were inspected using stage panels. "
           "Table 4. " + "; ".join(f"{escape(k)}: {v}" for k, v in
            sorted(counts.items(), key=lambda p: -p[1])) + ".")
    first = failures[0]
    r.image(RESULTS / "failure_cases" / f"{first['image']}.png", 155,
            f"Figure 5. Worst test case {escape(first['image'])}, IoU {first['iou']}.")
    r.text(f"Observed cause: {escape(first['cause'])}. Proposed fix: "
           f"{escape(first['proposed_fix'])}.")
    r.heading("Case index")
    r.pdf.setFont("Helvetica", 9)
    for index, row in enumerate(failures):
        if index % 2 == 0:
            r.pdf.setFillColor(colors.HexColor("#edf4f5"))
            r.pdf.rect(42, r.y - 12, W - 84, 13, fill=1, stroke=0)
        r.pdf.setFillColor(BLUE)
        r.pdf.drawString(48, r.y - 9, f"{row['image']}     {float(row['iou']):.4f}     {row['failure_category']}")
        r.y -= 14
    r.y -= 8
    r.text("The full review is in failure_review.csv. Proposed changes require a new "
           "development study before any future held-out evaluation.")
    r.start("8. Deployment and limitations")
    r.text("Install the pinned requirements, prepare the dataset as described in "
           "data/README.md, and run the command below on a raw photograph.")
    r.text("<font face='Courier'>python -m src.run_pipeline image.jpg --config "
           "configs/final.json --output mask.png --stages-dir stages</font>", 9)
    r.text("The CLI exports the mask and intermediate images and prints area fraction, "
           "component count and stage timings. Inspect the images and measurement "
           "before using the result.")
    r.text("The resized representation can lose fine cracks. Lighting, texture, "
           "unusual scale and annotation differences can alter results. This is an "
           "educational prototype. Structural decisions require qualified inspection "
           "and independent validation on representative sites.")
    r.heading("Reproduction")
    r.text("Run experiments.analyze_images, experiments.milestone4_study and "
           "experiments.evaluate_test with configs/final.json. Use a fresh output "
           "directory for any authorized repeat evaluation. The test runner refuses "
           "to overwrite an existing summary.")
    r.heading("Additional measurements")
    bonus = json.loads((ROOT / "experiments/bonus_summary.json").read_text())
    r.text(f"On {bonus['images']} development masks, lossless row-major RLE used "
           f"{bonus['rle_bytes']:,} bytes versus {bonus['raw_uint8_bytes']:,} bytes "
           f"for uint8 storage ({bonus['raw_to_rle_ratio']:.2f}x). "
           f"Bit packing used {bonus['packed_bits_bytes']:,} bytes and PNG "
           f"{bonus['png_bytes']:,} bytes. Every RLE round trip matched exactly.")
    r.text(f"Equivalent hole filling took {bonus['reference_fill_seconds']:.3f} s "
           f"with the reference implementation and {bonus['scipy_fill_seconds']:.3f} s "
           f"with SciPy ({bonus['fill_speedup']:.1f}x) across the same masks. "
           "These timings are machine dependent. Unit tests run in GitHub Actions "
           "on pushes and pull requests.")
    r.text("For the local browser interface run python -m app.demo. The captioned "
           "demonstration is in report/CSE281_Demo.mp4. Review outputs before use.", 9)
    r.start("9. Contributions and references")
    r.text("Table 5. Work packages recorded in the Milestone 3 allocation.")
    for line in (
        "Ahmed Abdelrahman — integration, data, baselines and enhancement; "
        "src/data.py, src/pipeline.py, src/enhancement.py.",
        "Mohamed Tamer — restoration and frequency; src/restoration.py, src/frequency.py.",
        "Yousef Walled — segmentation; src/segmentation.py.",
        "Omar Ashraf Elsaed — morphology, measurement and evaluation; "
        "src/morphology.py, src/evaluate.py.",
        "Mohamed Hosny — assigned dataset readiness and experiment reporting; "
        "review the recorded commits for individual contributions."
    ):
        r.text(escape(line), 10)
    r.heading("References")
    r.text("Özgenel, Ç. F. (2019). Concrete Crack Segmentation Dataset. "
           "Mendeley Data, V1. https://doi.org/10.17632/jwsn7tfbrp.1", 9)
    r.text("Dataset Ninja. Concrete Crack Segmentation. "
           "https://github.com/dataset-ninja/concrete-crack-segmentation-dataset", 9)
    r.text("CSE281 Course Project Specification. Alamein International University.", 9)
    r.pdf.save()
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
