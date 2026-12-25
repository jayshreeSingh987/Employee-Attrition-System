"""Aggregate PDFs for validated fictional snapshots. Run python -m src.reports."""
from io import BytesIO

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen.canvas import Canvas

from src.data_processing.data_loader import PROJECT_ROOT, load_data
from src.eda.department_attrition import department_summary
from src.eda.run_eda import compare

PINE, TEAL, PALE = "#143B38", "#087D70", "#E6F5EF"
MINT, GRAY, WHITE = "#93D6C0", "#486760", "#FFFFFF"
SAMPLE = "IBM fictional HR sample"


def overtime_note(groups):
    if not {"Yes", "No"}.issubset(groups.index):
        return "Both schedules are needed to compare overtime groups."
    gap = 100 * (groups.at["Yes", "rate"] - groups.at["No", "rate"])
    if abs(gap) < .005:
        return "The overtime groups have equal departure rates to two decimal places."
    direction = "higher" if gap > 0 else "lower"
    return f"The departure rate was {abs(gap):.2f} percentage points {direction} with overtime."


class Report:
    """A4 layout for the fixed categories in the validated IBM schema."""

    def __init__(self, source, count, pages):
        self.buffer = BytesIO()
        self.pdf = Canvas(self.buffer, pagesize=A4)
        self.pdf.setAuthor("Canopy People Analytics")
        self.pdf.setTitle("HR analytics" if pages > 1 else "Executive summary")
        self.source, self.count, self.pages = source, count, pages

    def text(self, x, y, value, size=11, color=PINE, bold=False, right=False):
        self.pdf.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        self.pdf.setFillColor(HexColor(color))
        draw = self.pdf.drawRightString if right else self.pdf.drawString
        draw(x, y, str(value).replace("–", "-"))

    def box(self, x, y, w, h, color, radius=0):
        self.pdf.setFillColor(HexColor(color))
        self.pdf.roundRect(x, y, w, h, radius, fill=1, stroke=0)

    def header(self, title, subtitle):
        self.box(0, 709, A4[0], A4[1]-709, PINE)
        self.box(38, 805, 12, 12, MINT, 6)
        self.text(57, 807, "CANOPY   /   PEOPLE ANALYTICS", 9, MINT, True)
        self.text(557, 807, f"{self.count:,} RECORDS", 9, MINT, True, True)
        self.text(38, 762, title, 28, WHITE, True)
        self.text(38, 733, subtitle, 11, WHITE)
        self.box(38, 56, 519, 1, MINT)
        self.text(38, 35, self.source, 9, GRAY)
        self.text(557, 35, f"{self.pdf.getPageNumber():02}   /   {self.pages:02}", 9, TEAL, True, True)

    def chart(self, y, title, table):
        self.text(38, y, title, 16, bold=True)
        for x, label in [(252, "EMPLOYEES"), (311, "LEFT"), (481, "0 TO 100%"), (557, "RATE")]:
            self.text(x, y+1, label, 8, GRAY, True, True)
        for group, n, left, rate in table.itertuples():
            y -= 28
            self.text(38, y, group, 10)
            self.text(252, y, f"{n:,}", 10, right=True)
            self.text(311, y, f"{left:,}", 10, right=True)
            self.box(332, y, 149, 7, PALE)
            if rate:
                self.box(332, y, 149*rate, 7, TEAL)
            self.text(557, y, f"{rate:.2%}", 11, TEAL, True, True)

    def note(self, y, title, *lines):
        self.box(38, y, 519, 48+17*len(lines), PALE, 9)
        self.text(53, y+22+17*len(lines), title, 12, TEAL, True)
        for i, line in enumerate(reversed(lines)):
            self.text(53, y+16+17*i, line, 10.5)


def pdf_bytes(data, *, source, detailed=False):
    """Build in memory using only aggregate counts from the supplied rows."""
    departments = department_summary(data)
    schedules = compare(data, "OverTime")
    n, left = len(data), int(departments.left.sum())
    report = Report(source, n, 3 if detailed else 1)
    report.header("Executive summary", "Employee attrition   /   Share of each group recorded as having left")
    metrics = [("EMPLOYEES", f"{n:,}"), ("LEFT", f"{left:,}"),
               ("STAYED", f"{n-left:,}"), ("ATTRITION", f"{left/n:.2%}")]
    for i, (label, value) in enumerate(metrics):
        x = 38 + 132*i
        report.box(x, 605, 123, 77, TEAL if i == 3 else PALE, 8)
        report.text(x+12, 659, label, 9, WHITE if i == 3 else TEAL, True)
        report.text(x+12, 623, value, 22, WHITE if i == 3 else PINE, True)
    report.chart(559, "Department", departments)
    top = departments.left.idxmax()
    if len(departments) > 1 and (departments.left == departments.left.max()).sum() == 1:
        report.text(38, 442, f"{top} accounted for {departments.left.max():,} of {left:,} departures.", 11, GRAY)
    report.chart(391, "Overtime", schedules)
    report.note(206, "Workload review", overtime_note(schedules),
                "Compare staffing and shift coverage within similar roles before changing schedules.")
    report.text(38, 166, "How to read the figures", 13, bold=True)
    report.text(38, 141, "Each rate divides departures by employees in that group. Small groups can vary widely.")
    report.text(38, 121, "The snapshot has no reporting period. It cannot establish trends or causes.")
    report.text(38, 101, "Use these fictional examples for group analysis only.")
    report.pdf.showPage()
    if detailed:
        report.header("Roles and satisfaction", "Roles ranked by departure rate   /   Satisfaction scored from 1 to 4")
        report.chart(659, "Job role", compare(data, "JobRole"))
        report.chart(350, "Job satisfaction", compare(data, "JobSatisfaction"))
        report.note(89, "Questions for a team review",
                    "Which roles have both a high rate and a large number of departures?",
                    "Check how long people held each role and when they answered the satisfaction survey.",
                    "The tables group the same employees in different ways. Do not add their totals.")
        report.pdf.showPage()
        report.header("Career and pay", "Years at this company, total work experience and monthly income")
        report.chart(661, "Company tenure", compare(data, "YearsAtCompany"))
        report.chart(469, "Experience", compare(data, "TotalWorkingYears"))
        report.chart(277, "Monthly income", compare(data, "MonthlyIncome"))
        report.text(38, 77, "Income uses the original units. The dataset does not specify a currency.", 10, GRAY)
        report.pdf.showPage()
    report.pdf.save()
    return report.buffer.getvalue()


if __name__ == "__main__":
    sample = load_data(PROJECT_ROOT / "data/processed/employee_attrition_clean.csv")
    destination = PROJECT_ROOT / "reports/exports"
    destination.mkdir(parents=True, exist_ok=True)
    for filename, full in [("executive_summary.pdf", False), ("hr_analytics.pdf", True)]:
        (destination / filename).write_bytes(pdf_bytes(sample, source=SAMPLE, detailed=full))
