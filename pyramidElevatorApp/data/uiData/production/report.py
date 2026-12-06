"""One house entrance's PDF report, in Hebrew (the old Streamlit report's look).

:func:`entranceReport` builds it with ReportLab, with matplotlib figures
(:mod:`.reportFigures`):

* a cover: the entrance's details, summary tiles and the GPS around it
  (the stay, its hull, the movement next to it, the switch);
* the vertical acceleration and barometric altitude around it, and its
  rides;
* a page per ride: its Δh, every predictor's Δh side by side, the
  template-match R² around it, the trapezoid fit and the ZUPT trajectory;
* how to read the report.

The rides are the entrance's segments as its analysis screen shows them
(:func:`pyramidElevatorApp.data.uiData.sessions.segments` with the screen's segmentor and
predictor): deleted rides are left out, edited and manual ones are in.

Hebrew is bidi-reordered by :func:`_rtl` (inline ReportLab tags kept as
they are), and bold needs a registered font *family*, or ``<b>`` is
ignored. Label / value pairs sit in separate table cells, so Hebrew and
numbers never share one reordered string.
"""
from __future__ import annotations

import io
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from pyramidElevatorDist import PredictAlgorithm, PredictionOutput
from pyramidElevatorDist.exceptions import DataNotFoundError
from pyramidElevatorApp.data.uiData import rides as ridesData
from pyramidElevatorApp.data.uiData import sessions
from pyramidElevatorApp.data.uiData.production import reportFigures as figs
from pyramidElevatorApp.data.uiData.production import runs
from pyramidElevatorApp.data.uiData.rides import Ride

__all__ = ["entranceReport", "reportFileName", "HEB"]

#: The report's fixed text.
HEB = {
    "report_title":   "דוח מעליות — כניסה",
    "subtitle":       "נסיעות מעלית והפרשי גובה סביב כניסה לבית",
    "metadata":       "נתוני הכניסה",
    "run_id":         "מזהה ריצה",
    "user":           "משתמש",
    "entrance":       "כניסה",
    "event":          "אירוע",
    "time":           "זמן",
    "stay_min":       "שהייה (דק')",
    "distance":       "מרחק מהמרכז (מ')",
    "sensor_window":  "חלון החיישנים",
    "algorithms":     "אלגוריתמים",
    "reconstruct":    "שחזור התאוצה האנכית",
    "source":         "מקור נתונים",
    "summary":        "סיכום",
    "n_rides":        "נסיעות מעלית",
    "gps_heading":    "סביבת ה-GPS של הכניסה",
    "arrival":        "הגעה",
    "departure":      "יציאה",
    "entrance_page":  "כניסה",
    "stay":           "שהייה",
    "minutes":        "דק'",
    "from_center":    "מהמרכז",
    "floors":         "קומות",
    "net_dh":         "סך הפרשי גובה",
    "n_accepted":     "התקבלו בבקרה",
    "signal_heading": "תאוצה אנכית וגובה ברומטרי סביב הכניסה",
    "rides_table":    "טבלת נסיעות",
    "col_idx":        "נסיעה",
    "col_type":       "סוג",
    "col_start":      "התחלה",
    "col_end":        "סיום",
    "col_dur":        "משך (ש')",
    "col_dh":         "הפרש גובה (מ')",
    "col_ci":         "רווח סמך (מ')",
    "col_accept":     "התקבל",
    "col_source":     "מקור",
    "col_quality":    "ציון איכות",
    "col_algo":       "אלגוריתם",
    "up":             "עלייה",
    "down":           "ירידה",
    "yes":            "כן",
    "no":             "לא",
    "found":          "זוהה",
    "edited":         "נערך",
    "manual":         "ידני",
    "ride_page":      "נסיעה",
    "duration":       "משך",
    "seconds":        "ש'",
    "reject_reason":  "סיבת דחייה",
    "edited_note":    "הנסיעה נערכה ביד בממשק (זמנים חדשים, הפרש גובה חושב מחדש)",
    "manual_note":    "הנסיעה סומנה ביד בממשק",
    "per_algo":       "מדדים לכל אלגוריתם",
    "trapezoid_accel":       "טרפז (זוג פולסים)",
    "zupt_accel":            "ZUPT (אינטגרציה כפולה)",
    "barometer_height_diff": "ברומטר (הפרש לחצים)",
    "corr_heading":   "ציון מתאם סביב הנסיעה",
    "trap_heading":   "התאמת טרפז לאות התאוצה",
    "zupt_heading":   "מסלול אינטגרציה (ZUPT) — מיקום משולב",
    "no_corr":        "אין עקומות מתאם לנסיעה זו",
    "no_trap_fit":    "אין התאמת טרפז זמינה לנסיעה זו",
    "no_zupt_curve":  "אין מסלול ZUPT זמין לנסיעה זו",
    "no_rides":       "לא נמצאו נסיעות מעלית בכניסה זו.",
    "how_to_read":    "איך לקרוא את הדוח",
    "how_to_read_body": (
        "הדוח מתאר כניסה אחת לבית: מעבר בין שהייה לתנועה (הגעה או יציאה) "
        "שזוהה בנתוני ה-GPS של המשתמש. סביב המעבר נותחו נתוני חיישני הטלפון "
        "20 דקות לכל צד. נסיעות מעלית זוהו בהתאמת תבנית של זוג פולסים טרפזיים "
        "לתאוצה האנכית, והפרש הגובה של כל נסיעה חושב במנבא שנבחר. עמודת רווח "
        "הסמך מציגה את חצי הרוחב של רווח סמך של 90% לאחר כיול קונפורמלי. "
        "נסיעה שסומנה 'לא התקבלה' נכשלה במסנן האיכות של המנבא: הפרש הגובה שלה "
        "מדווח, אך יש להתייחס אליו כבעל ביטחון נמוך. הנסיעות בדוח הן הנסיעות "
        "כפי שהן מופיעות במסך הניתוח: נסיעות שנמחקו אינן מופיעות, ונסיעות "
        "שמקורן 'נערך' או 'ידני' תוקנו או נוספו ביד. סך הפרש הגובה הוא סכום "
        "הפרשי הגובה של הנסיעות שהתקבלו, ומספר הקומות הוא הסך הזה חלקי גובה קומה."
    ),
}

# The old report's palette.
_PRIMARY = "#0f2a4a"
_ACCENT = "#1f6feb"
_UP_COLOR = figs.UP_COLOR
_DOWN_COLOR = figs.DOWN_COLOR
_OK_COLOR = "#27ae60"
_WARN_COLOR = "#c0392b"
_TEXT_MUTED = "#5b6677"
_BG_SOFT = "#f5f7fb"
_BORDER_SOFT = "#cfd4dc"
_ARRIVE_COLOR = "#2e7d32"
_LEAVE_COLOR = "#e65100"

# Hebrew-capable fonts, tried in order: (regular, bold or None, family).
_FONT_CANDIDATES: list[tuple[str, str | None, str]] = [
    ("/System/Library/Fonts/Supplemental/Arial.ttf",
     "/System/Library/Fonts/Supplemental/Arial Bold.ttf", "ArialHeb"),
    ("/Library/Fonts/Arial Unicode.ttf", None, "ArialUniHeb"),
    ("/System/Library/Fonts/Supplemental/Tahoma.ttf",
     "/System/Library/Fonts/Supplemental/Tahoma Bold.ttf", "TahomaHeb"),
    ("/usr/share/fonts/truetype/noto/NotoSansHebrew-Regular.ttf",
     "/usr/share/fonts/truetype/noto/NotoSansHebrew-Bold.ttf", "NotoHeb"),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
     "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "DejaVuHeb"),
]


def reportFileName(runId: str, index: int) -> str:
    return f"elevator_{re.sub(r'[^A-Za-z0-9._-]+', '_', runId)}_entrance_{int(index)}.pdf"


# --------------------------------------------------------------------------
# The report
# --------------------------------------------------------------------------

def entranceReport(runId: str, index: int, *, segmentor: str, predictor: str,
                   tz: str, reconstruct: str = "none") -> bytes:
    """The PDF of entrance ``index`` of run ``runId``: its segments as its
    analysis screen shows them with ``segmentor`` / ``predictor`` (the
    user's deletes and edits applied, the manual rides in). Times are in
    ``tz``; ``reconstruct`` is the orientation filter behind the vertical
    acceleration it draws."""
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_RIGHT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import Image, KeepTogether, PageBreak, SimpleDocTemplate, Spacer

    run = runs.loadRun(runId)
    entrance = next((e for e in run.entrances if e.index == int(index)), None)
    if entrance is None:
        raise DataNotFoundError(f"run {runId} has no entrance {index}.")
    target = sessions.entranceTarget(runId, entrance.index)
    found = sessions.segments(target, segmentor, predictor)
    totals = ridesData.summary(found)
    session = sessions.loadSession(target)

    font, bold = _registerFont()
    buf = io.BytesIO()
    margin = 1.6 * cm
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=margin, rightMargin=margin,
                            topMargin=1.4 * cm, bottomMargin=1.6 * cm,
                            title=f"Elevator report: {runId} entrance {entrance.index}",
                            author="ElevatorVerticalDist")
    width = (A4[0] - 2 * margin) / cm
    body = ParagraphStyle("Body", fontName=font, fontSize=10, alignment=TA_RIGHT,
                          leading=15, textColor=colors.HexColor("#1a2436"))
    pdf = _Pdf(font, bold, width, body)

    def image(png: bytes, aspect: float) -> Image:
        return Image(io.BytesIO(png), width=width * cm, height=width * cm * aspect)

    # ---------------- cover ----------------
    story: list = [pdf.hero(f"{HEB['report_title']} #{entrance.index}", HEB["subtitle"]),
                   Spacer(1, 0.4 * cm), pdf.heading(HEB["metadata"]),
                   pdf.metadata(_entranceFacts(run, entrance, segmentor, predictor,
                                               reconstruct, tz))]
    up = totals.net_height_m >= 0
    story += [Spacer(1, 0.4 * cm), pdf.heading(HEB["summary"]), pdf.tiles([
        (str(totals.rides), HEB["n_rides"], _ACCENT),
        (f"{totals.accepted} / {totals.rides}", HEB["n_accepted"],
         _OK_COLOR if totals.accepted == totals.rides else _PRIMARY),
        (f"{totals.net_height_m:+.2f}", f"{HEB['net_dh']} (מ')",
         _UP_COLOR if up else _DOWN_COLOR),
        (f"{totals.floors:+d}", HEB["floors"], _UP_COLOR if up else _DOWN_COLOR),
    ])]
    gpsPng = figs.entranceGpsPng(runs.entranceContexts(runId).get(entrance.index),
                                 (entrance.lat, entrance.lon), tz)
    if gpsPng:   # the heading never stays behind on its own
        story += [Spacer(1, 0.4 * cm), KeepTogether([pdf.heading(HEB["gps_heading"]),
                                                      image(gpsPng, 3.0 / 8.0)])]

    # ---------------- the signal and the rides ----------------
    story += [PageBreak(), pdf.entranceHeader(entrance, tz)]
    hasGyro = session.gyroscope is not None and len(session.gyroscope) > 0
    signal = figs.entranceSignalPng(
        sessions.reconstructed(target, reconstruct), session.barometer, found,
        hasGyro=hasGyro, reconstruct=reconstruct, tz=tz, entranceMs=entrance.timestamp_ms)
    if signal:
        story += [Spacer(1, 0.35 * cm), pdf.heading(HEB["signal_heading"]),
                  image(signal, 4.2 / 8.0)]
    story += [Spacer(1, 0.35 * cm), pdf.heading(HEB["rides_table"])]
    story.append(pdf.rideTable(found, tz) if found else pdf.paragraph(HEB["no_rides"]))
    for n, ride in enumerate(found, start=1):
        story += [PageBreak()] + _ridePage(pdf, target, session, entrance.index, n,
                                           ride, tz, image)

    # ---------------- how to read ----------------
    story += [PageBreak(), pdf.heading(HEB["how_to_read"]),
              pdf.paragraph(HEB["how_to_read_body"])]
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    footer = _footer(font, stamp)
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()


def _ridePage(pdf: "_Pdf", target: dict, session: Any, entranceIndex: int, n: int,
              ride: Ride, tz: str, image) -> list:
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import Paragraph, Spacer

    try:
        outputs = ridesData.predictAll(session, ride.start_ms, ride.end_ms, ride.direction)
    except ValueError as e:
        outputs = {a.value: str(e) for a in PredictAlgorithm}
    own = outputs.get(ride.predictor)
    score = own.score if isinstance(own, PredictionOutput) else None
    page: list = [pdf.rideHeader(entranceIndex, n, ride, tz), Spacer(1, 0.3 * cm),
                  pdf.metricCards(ride, score)]
    notes = []
    if not ride.accepted and ride.reject_reason:
        notes.append((f"<b>{_esc(HEB['reject_reason'])}:</b> {_esc(ride.reject_reason)}",
                      _WARN_COLOR))
    if ride.source in ("edited", "manual"):
        notes.append((_esc(HEB[f"{ride.source}_note"]), _TEXT_MUTED))
    for text, color in notes:
        page += [Spacer(1, 0.2 * cm), Paragraph(_rtl(text), ParagraphStyle(
            "Note", parent=pdf.body, textColor=colors.HexColor(color)))]
    page += [Spacer(1, 0.3 * cm), pdf.heading(HEB["per_algo"]), pdf.algorithmTable(outputs)]

    try:
        detail = sessions.rideDetail(target, ride.start_ms, ride.end_ms, ride.direction)
    except ValueError:
        detail = None
    for heading, png, aspect, empty in (
            (HEB["corr_heading"], figs.correlationPng(detail, tz) if detail else b"",
             2.1 / 7.6, HEB["no_corr"]),
            (HEB["trap_heading"], figs.trapezoidFitPng(detail) if detail else b"",
             2.2 / 7.6, HEB["no_trap_fit"]),
            (HEB["zupt_heading"],
             figs.zuptPositionPng(_output(outputs.get(PredictAlgorithm.ZUPT_ACCEL.value))),
             2.0 / 7.6, HEB["no_zupt_curve"])):
        page += [Spacer(1, 0.25 * cm), pdf.heading(heading)]
        page.append(image(png, aspect) if png else pdf.paragraph(empty))
    return page


def _output(value: Any) -> PredictionOutput | None:
    return value if isinstance(value, PredictionOutput) else None


# --------------------------------------------------------------------------
# Text
# --------------------------------------------------------------------------

def _local(ms: float | None, tz: str, fmt: str = "%Y-%m-%d %H:%M:%S") -> str:
    if ms is None or not math.isfinite(float(ms)):
        return "—"
    stamp = pd.Timestamp(float(ms), unit="ms", tz="UTC").tz_convert(tz)
    return stamp.strftime(fmt)


def _entranceFacts(run: runs.Run, entrance: runs.Entrance, segmentor: str,
                   predictor: str, reconstruct: str, tz: str) -> list[tuple[str, str]]:
    facts = [
        (HEB["run_id"], run.run_id),
        (HEB["user"], run.user_id),
        (HEB["entrance"], f"#{entrance.index}"),
        (HEB["event"], HEB[_event(entrance)]),
        (HEB["time"], f"{_local(entrance.timestamp_ms, tz)} ({tz})"),
        (HEB["stay_min"], _num(entrance.stay_duration_s / 60.0, ".0f")),
        (HEB["distance"], _num(entrance.distance_from_center_m, ".0f")),
        (HEB["sensor_window"], f"{_local(entrance.window_start_ms, tz, '%H:%M:%S')} – "
                               f"{_local(entrance.window_end_ms, tz, '%H:%M:%S')}"),
        (HEB["algorithms"], f"{segmentor} → {predictor}"),
        (HEB["reconstruct"], reconstruct),
    ]
    if run.source_note:
        facts.append((HEB["source"], run.source_note))
    return facts   # when it was made is in every page's footer


def _event(entrance: runs.Entrance) -> str:
    return "arrival" if entrance.direction == "move_to_stay" else "departure"


def _num(value: float | None, fmt: str) -> str:
    return "—" if value is None or not math.isfinite(float(value)) else format(float(value), fmt)


def _pm(value: float | None) -> str:
    text = _num(value, ".2f")
    return text if text == "—" else f"±{text}"


_TAG = re.compile(r"<[^<>]+>")
_HEBREW = re.compile(r"[\u0590-\u05FF]")


def _rtl(s: str) -> str:
    """Bidi-reorder ``s`` for drawing, leaving ReportLab's inline tags in
    their order (reordering them too would break the paragraph parser)."""
    if not _HEBREW.search(s):   # nothing right-to-left: leave it be
        return s
    try:
        from bidi.algorithm import get_display
    except ImportError:
        return s
    if "<" not in s:
        return get_display(s)
    parts, idx = [], 0
    for m in _TAG.finditer(s):
        if m.start() > idx:
            parts.append(get_display(s[idx:m.start()]))
        parts.append(m.group(0))
        idx = m.end()
    if idx < len(s):
        parts.append(get_display(s[idx:]))
    return "".join(parts)


def _esc(s: Any) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _registerFont() -> tuple[str, str]:
    """A registered Hebrew-capable family: ``(regular, bold)``; Helvetica
    (no Hebrew glyphs, but the PDF still builds) when none is found."""
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    candidates = list(_FONT_CANDIDATES)
    try:   # matplotlib ships DejaVu Sans: a last resort with Hebrew glyphs
        import matplotlib
        ttf = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        candidates.append((str(ttf / "DejaVuSans.ttf"), str(ttf / "DejaVuSans-Bold.ttf"),
                           "DejaVuMpl"))
    except Exception:
        pass
    for regular, boldPath, family in candidates:
        if family in pdfmetrics.getRegisteredFontNames():
            boldName = f"{family}-Bold"
            return family, (boldName if boldName in pdfmetrics.getRegisteredFontNames()
                            else family)
        if not Path(regular).exists():
            continue
        try:
            pdfmetrics.registerFont(TTFont(family, regular))
        except Exception:
            continue
        boldName = family
        if boldPath and Path(boldPath).exists():
            try:
                pdfmetrics.registerFont(TTFont(f"{family}-Bold", boldPath))
                boldName = f"{family}-Bold"
            except Exception:
                pass
        pdfmetrics.registerFontFamily(family, normal=family, bold=boldName,
                                      italic=family, boldItalic=boldName)
        return family, boldName
    return "Helvetica", "Helvetica-Bold"


def _footer(font: str, stamp: str):
    from reportlab.lib import colors

    def draw(canvas, doc):
        canvas.saveState()
        pageWidth = doc.pagesize[0]
        canvas.setFont(font, 8)
        canvas.setFillColor(colors.HexColor(_TEXT_MUTED))
        canvas.drawString(doc.leftMargin, 0.8 * 28, str(canvas.getPageNumber()))
        canvas.drawRightString(pageWidth - doc.rightMargin, 0.8 * 28, stamp)
        canvas.setStrokeColor(colors.HexColor(_BORDER_SOFT))
        canvas.setLineWidth(0.4)
        canvas.line(doc.leftMargin, 1.4 * 28, pageWidth - doc.rightMargin, 1.4 * 28)
        canvas.restoreState()
    return draw


# --------------------------------------------------------------------------
# Flowables
# --------------------------------------------------------------------------

class _Pdf:
    """The report's building blocks, sharing the fonts and the width (cm)."""

    def __init__(self, font: str, bold: str, width: float, body) -> None:
        self.font, self.bold, self.width, self.body = font, bold, width, body

    def _style(self, name: str, **kw):
        from reportlab.lib.styles import ParagraphStyle
        return ParagraphStyle(name, **kw)

    def paragraph(self, text: str, style=None):
        """Right-to-left body text. The lines are broken here, in reading
        order, and each is reordered on its own: reordering the whole text
        first would put its last line on top."""
        from reportlab.lib.units import cm
        from reportlab.pdfbase.pdfmetrics import stringWidth
        from reportlab.platypus import Paragraph

        style = style or self.body
        room = self.width * cm - 2
        lines, line = [], ""
        for word in text.split():
            longer = f"{line} {word}" if line else word
            if line and stringWidth(longer, style.fontName, style.fontSize) > room:
                lines.append(line)
                line = word
            else:
                line = longer
        if line:
            lines.append(line)
        return Paragraph("<br/>".join(_esc(_rtl(l)) for l in lines), style)

    def hero(self, title: str, subtitle: str):
        """The coloured title band."""
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_RIGHT
        from reportlab.lib.units import cm
        from reportlab.platypus import Paragraph, Table, TableStyle

        t = Paragraph(_rtl(title), self._style(
            "HeroTitle", fontName=self.bold, fontSize=22, alignment=TA_RIGHT,
            textColor=colors.white, leading=26))
        s = Paragraph(_rtl(subtitle), self._style(
            "HeroSub", fontName=self.font, fontSize=11, alignment=TA_RIGHT,
            textColor=colors.HexColor("#cfe0ff"), leading=14))
        table = Table([[t], [s]], colWidths=[self.width * cm])
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(_PRIMARY)),
            ("LEFTPADDING", (0, 0), (-1, -1), 18),
            ("RIGHTPADDING", (0, 0), (-1, -1), 18),
            ("TOPPADDING", (0, 0), (0, 0), 14),
            ("BOTTOMPADDING", (0, 0), (0, 0), 0),
            ("TOPPADDING", (0, 1), (0, 1), 0),
            ("BOTTOMPADDING", (0, 1), (0, 1), 14),
            ("LINEBELOW", (0, -1), (-1, -1), 3, colors.HexColor(_ACCENT)),
        ]))
        return table

    def heading(self, text: str):
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_RIGHT
        from reportlab.platypus import Paragraph
        return Paragraph(_rtl(text), self._style(
            "SectionH", fontName=self.bold, fontSize=12.5, alignment=TA_RIGHT,
            textColor=colors.HexColor(_PRIMARY), spaceBefore=8, spaceAfter=4))

    def metadata(self, rows: list[tuple[str, str]]):
        """Label (right, bold) / value (left) rows."""
        from reportlab.lib import colors
        from reportlab.lib.units import cm
        from reportlab.platypus import Table, TableStyle

        from reportlab.lib.enums import TA_LEFT
        from reportlab.platypus import Paragraph

        # values wrap: a long one (the data source note) stays in its cell
        value = self._style("MetaVal", fontName=self.font, fontSize=10, leading=13,
                            alignment=TA_LEFT, textColor=colors.HexColor("#1a2436"))
        table = Table([[Paragraph(_esc(_rtl(v)), value), _rtl(label)] for label, v in rows],
                      colWidths=[(self.width - 5.0) * cm, 5.0 * cm], hAlign="RIGHT")
        table.setStyle(TableStyle([
            ("FONTNAME", (0, 0), (0, -1), self.font),
            ("FONTNAME", (1, 0), (1, -1), self.bold),
            ("FONTSIZE", (0, 0), (-1, -1), 10),
            ("TEXTCOLOR", (1, 0), (1, -1), colors.HexColor(_PRIMARY)),
            ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#1a2436")),
            ("ALIGN", (0, 0), (0, -1), "LEFT"),
            ("ALIGN", (1, 0), (1, -1), "RIGHT"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.HexColor(_BG_SOFT), colors.white]),
            ("LINEBELOW", (0, 0), (-1, -2), 0.25, colors.HexColor(_BORDER_SOFT)),
            ("BOX", (0, 0), (-1, -1), 0.4, colors.HexColor(_BORDER_SOFT)),
        ]))
        return table

    def tiles(self, cells: list[tuple[str, str, str]]):
        """Coloured KPI tiles side by side: ``(value, label, colour)``."""
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_CENTER
        from reportlab.lib.units import cm
        from reportlab.platypus import Paragraph, Table, TableStyle

        value = self._style("TileVal", fontName=self.bold, fontSize=20, alignment=TA_CENTER,
                            textColor=colors.white, leading=24)
        label = self._style("TileLbl", fontName=self.font, fontSize=10, alignment=TA_CENTER,
                            textColor=colors.HexColor("#eaf2ff"), leading=12)
        tileWidth = (self.width - 0.6) / len(cells)
        tiles = []
        # right to left: the first tile is the rightmost
        for v, lbl, color in reversed(cells):
            tile = Table([[Paragraph(_rtl(v), value)], [Paragraph(_rtl(lbl), label)]],
                         colWidths=[tileWidth * cm])
            tile.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(color)),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 10),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
                ("LINEABOVE", (0, 0), (-1, 0), 3, colors.HexColor(_PRIMARY)),
            ]))
            tiles.append(tile)
        outer = Table([tiles], colWidths=[(self.width / len(cells)) * cm] * len(cells))
        outer.setStyle(TableStyle([
            ("LEFTPADDING", (0, 0), (-1, -1), 2), ("RIGHTPADDING", (0, 0), (-1, -1), 2),
            ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
        ]))
        return outer

    def _grid(self, header: list[str], rows: list[list[str]], widths: list[float],
              extra: list[tuple] = ()):
        """A table in the old report's style; ``header`` and ``rows`` are
        right to left already (the first column is the rightmost)."""
        from reportlab.lib import colors
        from reportlab.lib.units import cm
        from reportlab.platypus import Table, TableStyle

        data = [[_rtl(h) for h in reversed(header)]] + [list(reversed(r)) for r in rows]
        table = Table(data, repeatRows=1, hAlign="RIGHT",
                      colWidths=[w * cm for w in reversed(widths)])
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(_PRIMARY)),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), self.bold),
            ("FONTSIZE", (0, 0), (-1, 0), 8.5),
            ("TOPPADDING", (0, 0), (-1, 0), 7),
            ("BOTTOMPADDING", (0, 0), (-1, 0), 7),
            ("FONTNAME", (0, 1), (-1, -1), self.font),
            ("FONTSIZE", (0, 1), (-1, -1), 8.5),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor(_BG_SOFT)]),
            ("LINEBELOW", (0, 0), (-1, 0), 1, colors.HexColor(_ACCENT)),
            ("INNERGRID", (0, 1), (-1, -1), 0.25, colors.HexColor(_BORDER_SOFT)),
            ("BOX", (0, 0), (-1, -1), 0.4, colors.HexColor(_BORDER_SOFT)),
            *extra,
        ]))
        return table

    def _cell(self, column: int, row: int, ncols: int) -> tuple[int, int]:
        """The table cell of right-to-left column ``column`` (0 = rightmost)."""
        return (ncols - 1 - column, row)

    def rideTable(self, rides: list[Ride], tz: str):
        from reportlab.lib import colors
        header = [HEB["col_idx"], HEB["col_type"], HEB["col_start"], HEB["col_end"],
                  HEB["col_dur"], HEB["col_dh"], HEB["col_ci"], HEB["col_accept"],
                  HEB["col_source"]]
        widths = [1.3, 1.5, 2.0, 2.0, 1.6, 2.6, 2.4, 1.6]
        widths.append(self.width - sum(widths))
        rows, extra = [], []
        for r, ride in enumerate(rides, start=1):
            rows.append([
                str(r), _rtl(HEB[ride.direction]), _local(ride.start_ms, tz, "%H:%M:%S"),
                _local(ride.end_ms, tz, "%H:%M:%S"),
                f"{(ride.end_ms - ride.start_ms) / 1000.0:.1f}",
                _num(ride.height_m, "+.2f"), _num(ride.ci_m, ".2f"),
                _rtl(HEB["yes"] if ride.accepted else HEB["no"]),
                _rtl(HEB.get(ride.source, ride.source))])
            extra += [
                ("TEXTCOLOR", self._cell(1, r, 9), self._cell(1, r, 9),
                 colors.HexColor(_UP_COLOR if ride.direction == "up" else _DOWN_COLOR)),
                ("FONTNAME", self._cell(1, r, 9), self._cell(1, r, 9), self.bold),
                ("TEXTCOLOR", self._cell(7, r, 9), self._cell(7, r, 9),
                 colors.HexColor(_OK_COLOR if ride.accepted else _WARN_COLOR)),
                ("FONTNAME", self._cell(7, r, 9), self._cell(7, r, 9), self.bold)]
        return self._grid(header, rows, widths, extra)

    def algorithmTable(self, outputs: dict[str, Any]):
        from reportlab.lib import colors
        header = [HEB["col_algo"], HEB["col_dh"], HEB["col_ci"], HEB["col_quality"],
                  HEB["col_accept"]]
        widths = [4.8]
        widths += [(self.width - 4.8) / 4.0] * 4
        rows, extra = [], []
        for r, algorithm in enumerate(PredictAlgorithm, start=1):
            out = outputs.get(algorithm.value)
            name = _rtl(HEB.get(algorithm.value, algorithm.value))
            if not isinstance(out, PredictionOutput):
                rows.append([name, "—", "—", "—", "—"])
                continue
            rows.append([name, _num(out.height_m, "+.2f"), _pm(out.ci_m),
                         _num(out.score, ".2f"), _rtl(HEB["yes"] if out.accepted else HEB["no"])])
            extra.append(("TEXTCOLOR", self._cell(4, r, 5), self._cell(4, r, 5),
                          colors.HexColor(_OK_COLOR if out.accepted else _WARN_COLOR)))
        extra += [("FONTNAME", self._cell(0, 1, 5), self._cell(0, -1, 5), self.bold),
                  ("ALIGN", self._cell(0, 0, 5), self._cell(0, -1, 5), "RIGHT")]
        return self._grid(header, rows, widths, extra)

    def _pillHeader(self, title: str, subtitle: str, pill: str, pillColor: str):
        """A title and a subtitle on the right, a coloured pill on the left."""
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_CENTER, TA_RIGHT
        from reportlab.lib.units import cm
        from reportlab.platypus import Paragraph, Table, TableStyle

        t = Paragraph(_rtl(title), self._style(
            "PillTitle", fontName=self.bold, fontSize=16, alignment=TA_RIGHT,
            textColor=colors.HexColor(_PRIMARY), leading=20))
        s = Paragraph(_rtl(subtitle), self._style(
            "PillSub", fontName=self.font, fontSize=10, alignment=TA_RIGHT,
            textColor=colors.HexColor(_TEXT_MUTED), leading=14))
        p = Paragraph(_rtl(pill), self._style(
            "Pill", fontName=self.bold, fontSize=12, alignment=TA_CENTER,
            textColor=colors.white, leading=14))
        pillWidth, textWidth = 2.6 * cm, (self.width - 2.6) * cm
        block = Table([[t], [s]], colWidths=[textWidth])
        block.setStyle(TableStyle([
            ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 12),
            ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
        cell = Table([[p]], colWidths=[pillWidth], rowHeights=[1.0 * cm])
        cell.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(pillColor)),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
        outer = Table([[cell, block]], colWidths=[pillWidth, textWidth])
        outer.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
            ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("LINEBELOW", (0, 0), (-1, -1), 1.2, colors.HexColor(_BORDER_SOFT))]))
        return outer

    def entranceHeader(self, entrance: runs.Entrance, tz: str):
        event = _event(entrance)
        # A space or an en dash between two numbers would let the bidi
        # algorithm swap them, so dates, times and ranges stand apart.
        sub = (f"{_local(entrance.timestamp_ms, tz, '%H:%M:%S')}   ·   "
               f"{_local(entrance.timestamp_ms, tz, '%Y-%m-%d')}   ·   {HEB['stay']}: "
               f"{entrance.stay_duration_s / 60.0:.0f} {HEB['minutes']}")
        if entrance.distance_from_center_m is not None:
            sub += f"   ·   {entrance.distance_from_center_m:.0f} מ' {HEB['from_center']}"
        return self._pillHeader(f"{HEB['entrance_page']} #{entrance.index}", sub,
                                HEB[event],
                                _ARRIVE_COLOR if event == "arrival" else _LEAVE_COLOR)

    def rideHeader(self, entranceIndex: int, n: int, ride: Ride, tz: str):
        sub = (f"{_local(ride.start_ms, tz, '%H:%M:%S')}-{_local(ride.end_ms, tz, '%H:%M:%S')}"
               f"   ·   {HEB['duration']}: {(ride.end_ms - ride.start_ms) / 1000.0:.1f} "
               f"{HEB['seconds']}   ·   {HEB['entrance_page']} #{entranceIndex}")
        return self._pillHeader(f"{HEB['ride_page']} #{n}", sub, HEB[ride.direction],
                                _UP_COLOR if ride.direction == "up" else _DOWN_COLOR)

    def metricCards(self, ride: Ride, score: float | None):
        """Four cards: Δh, CI, quality, accepted."""
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_CENTER
        from reportlab.lib.units import cm
        from reportlab.platypus import Paragraph, Table, TableStyle

        dh = ride.height_m
        cards = [
            (HEB["col_dh"], _num(dh, "+.2f"), _UP_COLOR if (dh or 0) >= 0 else _DOWN_COLOR),
            (HEB["col_ci"], _pm(ride.ci_m), _ACCENT),
            (HEB["col_quality"], _num(score, ".2f"), _PRIMARY),
            (HEB["col_accept"], HEB["yes"] if ride.accepted else HEB["no"],
             _OK_COLOR if ride.accepted else _WARN_COLOR),
        ]
        value = self._style("CardVal", fontName=self.bold, fontSize=15, alignment=TA_CENTER,
                            textColor=colors.HexColor(_PRIMARY), leading=18)
        label = self._style("CardLbl", fontName=self.font, fontSize=8.5, alignment=TA_CENTER,
                            textColor=colors.HexColor(_TEXT_MUTED), leading=10)
        cardWidth = (self.width - 0.6) / 4.0
        tables = []
        for lbl, v, accent in reversed(cards):
            t = Table([[Paragraph(_rtl(v), value)], [Paragraph(_rtl(lbl), label)]],
                      colWidths=[cardWidth * cm])
            t.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), colors.white),
                ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor(_BORDER_SOFT)),
                ("LINEABOVE", (0, 0), (-1, 0), 2.5, colors.HexColor(accent)),
                ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (0, 0), 8), ("BOTTOMPADDING", (0, 0), (0, 0), 2),
                ("TOPPADDING", (0, 1), (0, 1), 0), ("BOTTOMPADDING", (0, 1), (0, 1), 8)]))
            tables.append(t)
        outer = Table([tables], colWidths=[(self.width / 4.0) * cm] * 4)
        outer.setStyle(TableStyle([
            ("LEFTPADDING", (0, 0), (-1, -1), 2), ("RIGHTPADDING", (0, 0), (-1, -1), 2),
            ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
        return outer
