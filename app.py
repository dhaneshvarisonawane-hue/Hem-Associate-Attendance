from fastapi import FastAPI, Form, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from datetime import datetime, date
import sqlite3
import hashlib
import math
import uvicorn
import cv2
import numpy as np
import base64
import os
from io import BytesIO
from fastapi.responses import StreamingResponse
from apscheduler.schedulers.background import BackgroundScheduler
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.chart import BarChart, Reference
import calendar
import json
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.base import MIMEBase
from email import encoders
import pandas as pd
from sklearn.ensemble import IsolationForest
import warnings
import atexit

warnings.filterwarnings("ignore")

app = FastAPI(title="Hem Associate Attendance")

FACE_DATA_DIR = "face_data"
EXPORT_DIR = "exports"
MODELS_DIR = "models"
LOGS_DIR = "logs"
for folder in [FACE_DATA_DIR, EXPORT_DIR, MODELS_DIR, LOGS_DIR]:
    os.makedirs(folder, exist_ok=True)

EMAIL_CONFIG = {
    "smtp_server": "smtp.gmail.com",
    "smtp_port": 587,
    "sender_email": "your_email@gmail.com",
    "sender_password": "your_password",
    "admin_email": "admin@hemm.com",
}

OFFICE = {
    "name": "Hemm Associate Office",
    "lat": 20.002854950757197,
    "lon": 73.7772884786439,
    "radius_m": 300,
}

conn = sqlite3.connect("attendance.db", check_same_thread=False)
c = conn.cursor()

c.execute(
    """CREATE TABLE IF NOT EXISTS users
       (id INTEGER PRIMARY KEY, name TEXT, email TEXT UNIQUE,
        password TEXT, role TEXT, dept TEXT, face_photo_path TEXT,
        face_encoding TEXT, employee_code TEXT UNIQUE,
        joining_date TEXT, phone TEXT, address TEXT,
        shift_start TEXT DEFAULT '09:00:00', shift_end TEXT DEFAULT '18:00:00')"""
)

c.execute(
    """CREATE TABLE IF NOT EXISTS attendance
       (id INTEGER PRIMARY KEY, user_id INTEGER, date TEXT,
        check_in TEXT, check_out TEXT, lat REAL, lon REAL,
        face_verified INTEGER DEFAULT 0, location_valid INTEGER DEFAULT 0,
        face_match_score REAL DEFAULT 0, check_in_photo TEXT,
        check_out_photo TEXT, overtime_hours REAL DEFAULT 0,
        break_minutes INTEGER DEFAULT 0, device_info TEXT,
        method TEXT DEFAULT 'face')"""
)

c.execute(
    """CREATE TABLE IF NOT EXISTS leaves
       (id INTEGER PRIMARY KEY, user_id INTEGER, name TEXT,
        type TEXT, start_date TEXT, end_date TEXT, reason TEXT,
        status TEXT, applied_on TEXT, approved_by TEXT,
        approved_on TEXT, documents TEXT)"""
)

c.execute(
    """CREATE TABLE IF NOT EXISTS holidays
       (id INTEGER PRIMARY KEY, date TEXT UNIQUE, name TEXT, type TEXT)"""
)

c.execute(
    """CREATE TABLE IF NOT EXISTS announcements
       (id INTEGER PRIMARY KEY, title TEXT, content TEXT,
        created_by TEXT, created_on TEXT, priority TEXT)"""
)

c.execute(
    """CREATE TABLE IF NOT EXISTS performance_reviews
       (id INTEGER PRIMARY KEY, user_id INTEGER, review_date TEXT,
        rating INTEGER, feedback TEXT, reviewer TEXT, quarter TEXT)"""
)

c.execute(
    """CREATE TABLE IF NOT EXISTS alerts_log
       (id INTEGER PRIMARY KEY, user_id INTEGER, type TEXT,
        message TEXT, timestamp TEXT, is_read INTEGER DEFAULT 0)"""
)

c.execute(
    """CREATE TABLE IF NOT EXISTS face_logs
       (id INTEGER PRIMARY KEY, user_id INTEGER, timestamp TEXT,
        match_score REAL, image_path TEXT, status TEXT)"""
)

c.execute(
    """CREATE TABLE IF NOT EXISTS secure_pins
       (id INTEGER PRIMARY KEY, pin TEXT, created_on TEXT, expires_on TEXT,
        created_by TEXT, active INTEGER DEFAULT 1)"""
)

c.execute(
    """CREATE TABLE IF NOT EXISTS leave_balances
       (id INTEGER PRIMARY KEY, user_id INTEGER UNIQUE,
        casual_total INTEGER DEFAULT 12, casual_used INTEGER DEFAULT 0,
        sick_total INTEGER DEFAULT 8, sick_used INTEGER DEFAULT 0,
        paid_total INTEGER DEFAULT 10, paid_used INTEGER DEFAULT 0,
        wfh_total INTEGER DEFAULT 12, wfh_used INTEGER DEFAULT 0,
        updated_on TEXT)"""
)

c.execute(
    """CREATE TABLE IF NOT EXISTS rewards
       (id INTEGER PRIMARY KEY, user_id INTEGER, month TEXT, title TEXT,
        points INTEGER, reason TEXT, created_on TEXT, created_by TEXT)"""
)

c.execute(
    """CREATE TABLE IF NOT EXISTS audit_logs
       (id INTEGER PRIMARY KEY, actor TEXT, action TEXT, entity TEXT,
        entity_id TEXT, details TEXT, timestamp TEXT)"""
)

conn.commit()


def column_exists(table, column):
    c.execute(f"PRAGMA table_info({table})")
    return any(row[1] == column for row in c.fetchall())


for user_column, user_definition in [
    ("face_photo_path", "TEXT"),
    ("face_encoding", "TEXT"),
    ("employee_code", "TEXT"),
    ("joining_date", "TEXT"),
    ("phone", "TEXT"),
    ("address", "TEXT"),
    ("shift_start", "TEXT DEFAULT '09:00:00'"),
    ("shift_end", "TEXT DEFAULT '18:00:00'"),
]:
    if not column_exists("users", user_column):
        c.execute(f"ALTER TABLE users ADD COLUMN {user_column} {user_definition}")
        conn.commit()
if not column_exists("attendance", "method"):
    c.execute("ALTER TABLE attendance ADD COLUMN method TEXT DEFAULT 'face'")
    conn.commit()

if not column_exists("attendance", "work_hours"):
    c.execute("ALTER TABLE attendance ADD COLUMN work_hours REAL DEFAULT 0")
    conn.commit()

if not column_exists("leaves", "days_count"):
    c.execute("ALTER TABLE leaves ADD COLUMN days_count INTEGER DEFAULT 1")
    conn.commit()

for announcement_column, announcement_definition in [
    ("content", "TEXT DEFAULT ''"),
    ("created_by", "TEXT DEFAULT 'System'"),
    ("created_on", "TEXT DEFAULT ''"),
    ("priority", "TEXT DEFAULT 'Normal'"),
]:
    if not column_exists("announcements", announcement_column):
        c.execute(f"ALTER TABLE announcements ADD COLUMN {announcement_column} {announcement_definition}")
        conn.commit()


def working_days_in_month(year, month):
    working_days = 0
    for week in calendar.monthcalendar(year, month):
        for day in week:
            if day and calendar.weekday(year, month, day) != 6:
                working_days += 1
    return working_days


def hash_password(pwd):
    return hashlib.sha256(pwd.encode()).hexdigest()


def check_location(lat, lon):
    distance = math.sqrt((lat - OFFICE["lat"]) ** 2 + (lon - OFFICE["lon"]) ** 2) * 111000
    return distance <= OFFICE["radius_m"], distance


def decode_base64_image(image_base64):
    if "," in image_base64:
        image_base64 = image_base64.split(",", 1)[1]
    image_data = base64.b64decode(image_base64)
    nparr = np.frombuffer(image_data, np.uint8)
    return cv2.imdecode(nparr, cv2.IMREAD_COLOR)


def find_single_face(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = face_cascade.detectMultiScale(gray, 1.1, 5)
    if len(faces) == 0:
        return None, "No face detected. Please use good lighting and face the camera."
    if len(faces) > 1:
        return None, f"Multiple faces detected ({len(faces)}). Please keep only one face visible."
    x, y, w, h = faces[0]
    return image[y : y + h, x : x + w], "Face detected"


def get_face_encoding(face_roi):
    try:
        if face_roi is None or face_roi.size == 0:
            return None

        resized = cv2.resize(face_roi, (160, 160))
        hist_b = cv2.calcHist([resized], [0], None, [32], [0, 256])
        hist_g = cv2.calcHist([resized], [1], None, [32], [0, 256])
        hist_r = cv2.calcHist([resized], [2], None, [32], [0, 256])
        cv2.normalize(hist_b, hist_b)
        cv2.normalize(hist_g, hist_g)
        cv2.normalize(hist_r, hist_r)

        gray_face = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray_face, 50, 150)
        lap_var = float(cv2.Laplacian(gray_face, cv2.CV_64F).var())
        edge_density = float(np.sum(edges > 0) / edges.size)

        return {
            "hist_r": hist_r.flatten().astype(float).tolist(),
            "hist_g": hist_g.flatten().astype(float).tolist(),
            "hist_b": hist_b.flatten().astype(float).tolist(),
            "edge_density": edge_density,
            "sharpness": lap_var,
            "face_size": [int(face_roi.shape[1]), int(face_roi.shape[0])],
        }
    except Exception as exc:
        print(f"Face encoding error: {exc}")
        return None


def compare_faces(encoding1, encoding2):
    if not encoding1 or not encoding2:
        return 0.0
    try:
        hist_r1 = np.array(encoding1["hist_r"], dtype=np.float32)
        hist_g1 = np.array(encoding1["hist_g"], dtype=np.float32)
        hist_b1 = np.array(encoding1["hist_b"], dtype=np.float32)
        hist_r2 = np.array(encoding2["hist_r"], dtype=np.float32)
        hist_g2 = np.array(encoding2["hist_g"], dtype=np.float32)
        hist_b2 = np.array(encoding2["hist_b"], dtype=np.float32)

        score_r = float(cv2.compareHist(hist_r1, hist_r2, cv2.HISTCMP_CORREL))
        score_g = float(cv2.compareHist(hist_g1, hist_g2, cv2.HISTCMP_CORREL))
        score_b = float(cv2.compareHist(hist_b1, hist_b2, cv2.HISTCMP_CORREL))
        edge_score = 1 - abs(float(encoding1["edge_density"]) - float(encoding2["edge_density"]))

        w1, h1 = encoding1["face_size"]
        w2, h2 = encoding2["face_size"]
        size_score = min(w1 / max(w2, 1), w2 / max(w1, 1), h1 / max(h2, 1), h2 / max(h1, 1))

        final_score = score_r * 0.28 + score_g * 0.28 + score_b * 0.22 + edge_score * 0.12 + size_score * 0.10
        return round(max(0.0, min(1.0, final_score)), 4)
    except Exception as exc:
        print(f"Face comparison error: {exc}")
        return 0.0


def create_alert(user_id, alert_type, message):
    c.execute(
        """INSERT INTO alerts_log (user_id, type, message, timestamp, is_read)
           VALUES (?, ?, ?, ?, ?)""",
        (user_id, alert_type, message, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), 0),
    )
    conn.commit()


def log_action(actor, action, entity, entity_id="", details=""):
    c.execute(
        """INSERT INTO audit_logs (actor, action, entity, entity_id, details, timestamp)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (actor, action, entity, str(entity_id), details, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
    )
    conn.commit()


def leave_days(start_date, end_date):
    start = datetime.strptime(start_date, "%Y-%m-%d").date()
    end = datetime.strptime(end_date, "%Y-%m-%d").date()
    if end < start:
        raise ValueError("End date cannot be before start date")
    return (end - start).days + 1


def ensure_leave_balance(user_id):
    c.execute("SELECT id FROM leave_balances WHERE user_id=?", (user_id,))
    if not c.fetchone():
        c.execute(
            "INSERT INTO leave_balances (user_id, updated_on) VALUES (?, ?)",
            (user_id, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        )
        conn.commit()


def get_leave_summary(user_id):
    ensure_leave_balance(user_id)
    c.execute(
        """SELECT casual_total, casual_used, sick_total, sick_used,
                  paid_total, paid_used, wfh_total, wfh_used
           FROM leave_balances WHERE user_id=?""",
        (user_id,),
    )
    row = c.fetchone()
    data = {
        "Casual": {"total": row[0], "used": row[1]},
        "Sick": {"total": row[2], "used": row[3]},
        "Paid": {"total": row[4], "used": row[5]},
        "Work from home": {"total": row[6], "used": row[7]},
    }
    for item in data.values():
        item["remaining"] = max(0, item["total"] - item["used"])
    return data


def leave_column_for_type(leave_type):
    mapping = {
        "Casual": "casual_used",
        "Sick": "sick_used",
        "Paid": "paid_used",
        "Work from home": "wfh_used",
    }
    return mapping.get(leave_type)


def calculate_work_hours(check_in, check_out):
    if not check_in or not check_out:
        return 0
    in_time = datetime.strptime(check_in, "%H:%M:%S")
    out_time = datetime.strptime(check_out, "%H:%M:%S")
    return round((out_time - in_time).seconds / 3600, 2)


def month_key(year=None, month=None):
    now = datetime.now()
    return f"{year or now.year}-{(month or now.month):02d}"


def send_email_alert(to_email, subject, body, attachment=None):
    try:
        if EMAIL_CONFIG["sender_email"] == "your_email@gmail.com":
            print(f"Email would be sent to {to_email}: {subject}")
            return True

        msg = MIMEMultipart()
        msg["From"] = EMAIL_CONFIG["sender_email"]
        msg["To"] = to_email
        msg["Subject"] = subject
        msg.attach(MIMEText(body, "html"))

        if attachment and os.path.exists(attachment):
            with open(attachment, "rb") as f:
                part = MIMEBase("application", "octet-stream")
                part.set_payload(f.read())
                encoders.encode_base64(part)
                part.add_header("Content-Disposition", f"attachment; filename={os.path.basename(attachment)}")
                msg.attach(part)

        server = smtplib.SMTP(EMAIL_CONFIG["smtp_server"], EMAIL_CONFIG["smtp_port"])
        server.starttls()
        server.login(EMAIL_CONFIG["sender_email"], EMAIL_CONFIG["sender_password"])
        server.send_message(msg)
        server.quit()
        return True
    except Exception as exc:
        print(f"Email error: {exc}")
        return False


def get_active_pin():
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    c.execute(
        "SELECT pin, expires_on FROM secure_pins WHERE active=1 AND expires_on>=? ORDER BY id DESC LIMIT 1",
        (now,),
    )
    return c.fetchone()


def generate_daily_pin(created_by="system"):
    today_seed = datetime.now().strftime("%Y%m%d") + created_by
    pin = str(int(hashlib.sha256(today_seed.encode()).hexdigest(), 16))[-6:]
    now = datetime.now()
    expires = now.replace(hour=23, minute=59, second=59).strftime("%Y-%m-%d %H:%M:%S")
    c.execute("UPDATE secure_pins SET active=0 WHERE active=1")
    c.execute(
        "INSERT INTO secure_pins (pin, created_on, expires_on, created_by, active) VALUES (?,?,?,?,1)",
        (pin, now.strftime("%Y-%m-%d %H:%M:%S"), expires, created_by),
    )
    conn.commit()
    return pin, expires


def detect_anomalies(user_id):
    c.execute("SELECT date, check_in FROM attendance WHERE user_id=? AND check_in IS NOT NULL", (user_id,))
    data = c.fetchall()
    if len(data) < 10:
        return []
    df = pd.DataFrame(data, columns=["date", "check_in"])
    df["hour"] = pd.to_datetime(df["check_in"], format="%H:%M:%S").dt.hour
    df["minute"] = pd.to_datetime(df["check_in"], format="%H:%M:%S").dt.minute
    predictions = IsolationForest(contamination=0.1, random_state=42).fit_predict(df[["hour", "minute"]].values)
    return df[predictions == -1]["date"].tolist()


def calculate_overtime(user_id, month, year):
    c.execute(
        """SELECT check_in, check_out FROM attendance
           WHERE user_id=? AND strftime('%m', date)=? AND strftime('%Y', date)=?
           AND check_in IS NOT NULL AND check_out IS NOT NULL""",
        (user_id, f"{month:02d}", str(year)),
    )
    total = 0
    for check_in, check_out in c.fetchall():
        worked = (datetime.strptime(check_out, "%H:%M:%S") - datetime.strptime(check_in, "%H:%M:%S")).seconds / 3600
        total += max(0, worked - 9)
    return round(total, 2)


def employee_month_metrics(user_id, year, month):
    c.execute(
        """SELECT date, check_in, check_out, face_verified, location_valid, overtime_hours, work_hours
           FROM attendance
           WHERE user_id=? AND strftime('%m', date)=? AND strftime('%Y', date)=?""",
        (user_id, f"{month:02d}", str(year)),
    )
    records = c.fetchall()
    present_days = len(records)
    late_days = sum(1 for r in records if r[1] and r[1] > "09:15:00")
    face_days = sum(1 for r in records if r[3])
    location_days = sum(1 for r in records if r[4])
    overtime = round(sum(r[5] or 0 for r in records), 2)
    work_hours = round(sum(r[6] or calculate_work_hours(r[1], r[2]) for r in records), 2)
    working_days = working_days_in_month(year, month)
    attendance_score = min(100, (present_days / working_days * 100) if working_days else 0)
    punctuality_score = ((present_days - late_days) / present_days * 100) if present_days else 0
    verification_score = (face_days / present_days * 100) if present_days else 0
    location_score = (location_days / present_days * 100) if present_days else 0
    score = round(attendance_score * 0.45 + punctuality_score * 0.25 + verification_score * 0.20 + location_score * 0.10)
    return {
        "present_days": present_days,
        "late_days": late_days,
        "face_days": face_days,
        "location_days": location_days,
        "overtime": overtime,
        "work_hours": work_hours,
        "working_days": working_days,
        "score": score,
    }


def reward_candidates(year=None, month=None):
    now = datetime.now()
    year = year or now.year
    month = month or now.month
    c.execute("SELECT id, name, dept FROM users WHERE role='employee'")
    rows = []
    for user_id, name, dept in c.fetchall():
        metrics = employee_month_metrics(user_id, year, month)
        if metrics["present_days"] == 0:
            continue
        rows.append({"user_id": user_id, "name": name, "dept": dept, **metrics})
    rows.sort(key=lambda x: (x["score"], x["present_days"], x["work_hours"]), reverse=True)
    return rows


def award_monthly_rewards(year=None, month=None, created_by="System"):
    key = month_key(year, month)
    winners = reward_candidates(year, month)[:3]
    titles = ["Employee of the Month", "Consistency Champion", "Punctuality Star"]
    for idx, winner in enumerate(winners):
        title = titles[idx]
        c.execute("SELECT id FROM rewards WHERE user_id=? AND month=? AND title=?", (winner["user_id"], key, title))
        if c.fetchone():
            continue
        reason = f"Score {winner['score']} with {winner['present_days']} present days and {winner['late_days']} late days."
        c.execute(
            """INSERT INTO rewards (user_id, month, title, points, reason, created_on, created_by)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (winner["user_id"], key, title, max(50, winner["score"]), reason, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), created_by),
        )
        create_alert(winner["user_id"], "Reward", f"You received {title} for {key}.")
        c.execute("SELECT email FROM users WHERE id=?", (winner["user_id"],))
        email = c.fetchone()
        if email:
            send_email_alert(email[0], f"Reward: {title}", f"Congratulations! You received {title}.<br>{reason}")
    conn.commit()
    log_action(created_by, "GENERATE_REWARDS", "rewards", key, f"{len(winners)} winner(s) calculated")
    return winners


def update_employee_badges(user_id):
    badges = []
    c.execute("SELECT COUNT(*) FROM attendance WHERE user_id=? AND face_verified=1", (user_id,))
    face_verified_count = c.fetchone()[0]
    if face_verified_count >= 100:
        badges.append("Face Recognition Master")
    elif face_verified_count >= 50:
        badges.append("Face Recognition Pro")

    c.execute("SELECT COUNT(*) FROM attendance WHERE user_id=? AND check_in <= '09:00:00'", (user_id,))
    if c.fetchone()[0] >= 50:
        badges.append("Early Bird Champion")

    c.execute("SELECT COUNT(*) FROM attendance WHERE user_id=?", (user_id,))
    if c.fetchone()[0] >= 200:
        badges.append("Perfect Attendance Star")

    c.execute("SELECT COUNT(*) FROM attendance WHERE user_id=? AND location_valid=1", (user_id,))
    if c.fetchone()[0] >= 30:
        badges.append("Verified Workplace Regular")
    return badges


def generate_smart_insights(user_id):
    insights = []
    c.execute(
        """SELECT date, check_in, face_match_score, location_valid
           FROM attendance WHERE user_id=? ORDER BY date DESC LIMIT 30""",
        (user_id,),
    )
    records = c.fetchall()
    if not records:
        return ["Start checking in to receive personalized attendance insights."]

    late_days = sum(1 for r in records if r[1] and r[1] > "09:15:00")
    low_face_scores = sum(1 for r in records if r[2] and r[2] < 0.60)
    location_issues = sum(1 for r in records if r[3] == 0)
    anomalies = detect_anomalies(user_id)

    if late_days > len(records) * 0.3:
        insights.append(f"You were late {late_days} times in recent records. A 10 minute earlier start would improve punctuality.")
    if low_face_scores > 5:
        insights.append("Several face scans had low match scores. Re-registering your face in bright light can improve reliability.")
    if location_issues > 3:
        insights.append("Multiple check-ins were outside the office radius. Confirm location permissions before check-in.")
    if anomalies:
        insights.append(f"Unusual check-in patterns found on {len(anomalies)} day(s).")
    if not insights:
        insights.append("Strong attendance pattern. Keep the same routine.")
    return insights[:5]


def process_voice_command(command_text, user_id):
    command = command_text.lower()
    if "check in" in command:
        return {"action": "checkin", "message": "Opening check-in page"}
    if "check out" in command:
        return {"action": "checkout", "message": "Opening check-out page"}
    if "apply leave" in command:
        return {"action": "leave", "message": "Opening leave form"}
    if "my status" in command or "my attendance" in command:
        today = datetime.now().strftime("%Y-%m-%d")
        c.execute("SELECT check_in, check_out FROM attendance WHERE user_id=? AND date=?", (user_id, today))
        row = c.fetchone()
        if row and row[0] and not row[1]:
            return {"action": "status", "message": "You are currently checked in"}
        return {"action": "status", "message": "You are currently checked out"}
    return {"action": "help", "message": "Try: Check In, Check Out, Apply Leave, or My Status"}


def export_comprehensive_report(filepath, year, month):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Executive Summary"
    title = f"Attendance Report - {calendar.month_name[month]} {year}"
    ws["A1"] = title
    ws["A1"].font = Font(size=18, bold=True, color="FFFFFF")
    ws["A1"].fill = PatternFill("solid", fgColor="1F2937")
    ws.merge_cells("A1:H1")

    c.execute("SELECT COUNT(*) FROM users WHERE role='employee'")
    total_employees = c.fetchone()[0]
    c.execute(
        """SELECT COUNT(DISTINCT user_id) FROM attendance
           WHERE strftime('%m', date)=? AND strftime('%Y', date)=?""",
        (f"{month:02d}", str(year)),
    )
    active_employees = c.fetchone()[0] or 0
    working_days = working_days_in_month(year, month)

    rows = [
        ["Metric", "Value"],
        ["Total Employees", total_employees],
        ["Active Employees", active_employees],
        ["Attendance Coverage", f"{(active_employees / total_employees * 100) if total_employees else 0:.1f}%"],
        ["Working Days", working_days],
    ]
    for row in rows:
        ws.append(row)

    ws_dept = wb.create_sheet("Department Analysis")
    ws_dept.append(["Department", "Employees", "Active Employees", "Coverage %"])
    c.execute("SELECT DISTINCT dept FROM users WHERE role='employee'")
    for (dept_name,) in c.fetchall():
        c.execute("SELECT COUNT(*) FROM users WHERE dept=? AND role='employee'", (dept_name,))
        emp_count = c.fetchone()[0]
        c.execute(
            """SELECT COUNT(DISTINCT a.user_id)
               FROM attendance a JOIN users u ON a.user_id=u.id
               WHERE u.dept=? AND strftime('%m', a.date)=? AND strftime('%Y', a.date)=?""",
            (dept_name, f"{month:02d}", str(year)),
        )
        active = c.fetchone()[0] or 0
        ws_dept.append([dept_name, emp_count, active, round((active / emp_count * 100) if emp_count else 0, 1)])

    ws_detail = wb.create_sheet("Employee Detail")
    ws_detail.append(["Employee", "Department", "Present Days", "Late Days", "Overtime Hours", "Face Verified Days"])
    c.execute("SELECT id, name, dept FROM users WHERE role='employee' ORDER BY name")
    for user_id, name, dept in c.fetchall():
        c.execute(
            """SELECT check_in, face_verified FROM attendance
               WHERE user_id=? AND strftime('%m', date)=? AND strftime('%Y', date)=?""",
            (user_id, f"{month:02d}", str(year)),
        )
        records = c.fetchall()
        late = sum(1 for r in records if r[0] and r[0] > "09:15:00")
        face_days = sum(1 for r in records if r[1])
        ws_detail.append([name, dept, len(records), late, calculate_overtime(user_id, month, year), face_days])

    for sheet in wb.worksheets:
        for cell in sheet[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="2563EB")
            cell.alignment = Alignment(horizontal="center")
        for col in sheet.columns:
            sheet.column_dimensions[col[0].column_letter].width = 22

    if ws_dept.max_row > 1:
        chart = BarChart()
        chart.title = "Department Coverage"
        chart.y_axis.title = "Coverage %"
        data = Reference(ws_dept, min_col=4, min_row=1, max_row=ws_dept.max_row)
        cats = Reference(ws_dept, min_col=1, min_row=2, max_row=ws_dept.max_row)
        chart.add_data(data, titles_from_data=True)
        chart.set_categories(cats)
        ws_dept.add_chart(chart, "F2")

    wb.save(filepath)
    return filepath


def generate_daily_backup():
    date_str = datetime.now().strftime("%Y-%m-%d")
    filepath = os.path.join(EXPORT_DIR, f"attendance_backup_{date_str}.xlsx")
    export_comprehensive_report(filepath, datetime.now().year, datetime.now().month)
    print(f"Automatic daily backup saved: {filepath}")


scheduler = BackgroundScheduler()
scheduler.add_job(generate_daily_backup, "cron", hour=23, minute=59)
scheduler.start()


HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Hem Associate Attendance</title>
    <style>
        :root{
            --ink:#172033;--muted:#65738a;--line:#d9e2ee;--panel:#ffffff;
            --brand:#0f766e;--brand2:#7c3aed;--warn:#f59e0b;--danger:#ef4444;
            --bg:#f2f7f5;--soft:#f7fafc;--shadow:0 18px 40px rgba(20,33,61,.10);
        }
        *{box-sizing:border-box} body{margin:0;font-family:Inter,Segoe UI,Arial,sans-serif;background:var(--bg);color:var(--ink)}
        .shell{min-height:100vh;display:grid;grid-template-columns:280px 1fr}
        .sidebar{background:linear-gradient(180deg,#063f3b,#172033);color:white;padding:22px;position:sticky;top:0;height:100vh;overflow:auto}
        .brand{display:flex;gap:12px;align-items:center;margin-bottom:26px}
        .mark{width:42px;height:42px;border-radius:8px;background:linear-gradient(135deg,var(--brand),var(--brand2));display:grid;place-items:center;font-weight:800}
        .brand h1{font-size:18px;margin:0}.brand p{margin:3px 0 0;color:#aeb8c8;font-size:12px}
        .nav{display:grid;gap:8px}.nav button,.ghost{width:100%;border:0;border-radius:8px;padding:12px 13px;background:transparent;color:#dce6f3;text-align:left;cursor:pointer;font-weight:650}
        .nav button:hover,.nav button.active{background:#1d2939;color:white}.ghost{border:1px solid #344054;margin-top:14px;text-align:center}
        main{padding:28px;max-width:1280px;width:100%;margin:auto}.topbar{display:flex;justify-content:space-between;gap:16px;align-items:center;margin-bottom:22px}
        .kicker{color:var(--brand);font-weight:800;text-transform:uppercase;font-size:12px;letter-spacing:.08em}.title{font-size:30px;margin:4px 0}.sub{color:var(--muted);margin:0}
        .grid{display:grid;gap:18px}.stats{grid-template-columns:repeat(4,minmax(0,1fr));margin-bottom:18px}.two{grid-template-columns:1.2fr .8fr}.three{grid-template-columns:repeat(3,1fr)}
        .card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:20px;box-shadow:var(--shadow)}
        .stat{background:linear-gradient(180deg,#fff,#f8fbff);border-left:4px solid var(--brand)}
        .stat h3{margin:0;color:var(--muted);font-size:13px}.stat .value{font-size:34px;font-weight:850;margin-top:8px}.stat small{color:var(--muted)}
        input,select,textarea{width:100%;border:1px solid var(--line);border-radius:8px;padding:11px 12px;margin:7px 0 14px;background:white;color:var(--ink);font:inherit}
        label{font-weight:700;font-size:13px} button{border:0;border-radius:8px;background:var(--brand);color:white;padding:11px 16px;font-weight:800;cursor:pointer}
        button:hover{filter:brightness(.96)} .btnrow{display:flex;gap:10px;flex-wrap:wrap}.secondary{background:#e8eef7;color:#1f2937}.dangerbtn{background:var(--danger)}.okbtn{background:#16a34a}.purple{background:var(--brand2)}
        .record{border:1px solid var(--line);border-radius:10px;padding:13px;margin:10px 0;background:#fbfdff}.badge{display:inline-flex;padding:4px 8px;border-radius:999px;font-size:12px;font-weight:800;margin:3px 4px 3px 0}
        .success{background:#dcfce7;color:#166534}.danger{background:#fee2e2;color:#991b1b}.warning{background:#fef3c7;color:#92400e}.info{background:#dbeafe;color:#1e40af}
        .alert{padding:13px;border-radius:10px;background:#ecfeff;color:#155e75;border:1px solid #a5f3fc;margin:12px 0}.video{position:relative;max-width:560px}.video video,.video canvas{width:100%;border-radius:12px;border:1px solid var(--line);background:#111827}
        .face-status{position:absolute;left:12px;right:12px;bottom:12px;background:rgba(15,23,42,.78);color:white;border-radius:8px;padding:9px;text-align:center;font-size:13px}
        table{width:100%;border-collapse:collapse}th,td{padding:10px;border-bottom:1px solid var(--line);text-align:left}th{color:var(--muted);font-size:12px;text-transform:uppercase}
        .heatmap{display:grid;grid-template-columns:repeat(7,1fr);gap:7px}.day{aspect-ratio:1;border-radius:7px;background:#e5e7eb;display:grid;place-items:center;font-size:12px;color:#475569}.present{background:#bbf7d0}.late{background:#fde68a}.missed{background:#fecaca}
        .chart{display:grid;gap:10px}.barrow{display:grid;grid-template-columns:72px 1fr 54px;gap:10px;align-items:center}.bar{height:12px;background:#e5e7eb;border-radius:999px;overflow:hidden}.bar span{display:block;height:100%;background:linear-gradient(90deg,var(--brand),var(--brand2));border-radius:999px}.mini{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px}.mini .box{background:#f8fafc;border:1px solid var(--line);border-radius:10px;padding:13px}.mini b{font-size:24px;color:var(--brand)}
        .loginwrap{min-height:100vh;display:grid;place-items:center;padding:24px;background:radial-gradient(circle at 15% 20%,#dbeafe,transparent 30%),radial-gradient(circle at 80% 10%,#ccfbf1,transparent 24%),var(--bg)}
        .login{max-width:980px;width:100%;display:grid;grid-template-columns:1fr 1fr;gap:18px}.hero{background:#101828;color:white;border-radius:16px;padding:32px;box-shadow:var(--shadow);display:flex;flex-direction:column;justify-content:space-between;min-height:440px}.hero h1{font-size:38px;line-height:1.05;margin:0 0 12px}.hero p{color:#cbd5e1}.pill{display:inline-flex;background:#1d2939;border:1px solid #344054;border-radius:999px;padding:7px 10px;color:#dbeafe;font-size:12px;font-weight:800;margin:4px}
        .voice{position:fixed;right:22px;bottom:22px;width:58px;height:58px;border-radius:50%;box-shadow:var(--shadow);font-size:20px}
        @media(max-width:950px){.shell{grid-template-columns:1fr}.sidebar{position:relative;height:auto}.stats,.two,.three,.login{grid-template-columns:1fr}.topbar{display:block}main{padding:18px}}
    </style>
</head>
<body>
<div id="app"></div>
<button class="voice" onclick="startVoiceCommand()" title="Voice command">Mic</button>
<script>
let user=null, stream=null, recognition=null;
if('webkitSpeechRecognition' in window){recognition=new webkitSpeechRecognition();recognition.continuous=false;recognition.lang='en-US';recognition.onresult=e=>processVoiceCommand(e.results[0][0].transcript);}
function app(){return document.getElementById('app')}
async function api(url,data){let opts={method:'POST'};if(data){opts.body=new FormData();Object.keys(data).forEach(k=>opts.body.append(k,data[k]));}let r=await fetch(url,opts);return await r.json();}
async function get(url){let r=await fetch(url);return await r.json();}
function layout(content,active='dashboard'){
 let admin=user&&user.role==='admin';
 app().innerHTML='<div class="shell"><aside class="sidebar"><div class="brand"><div class="mark">H</div><div><h1>Hem Associate Attendance</h1><p>Workforce Management System</p></div></div><div class="nav">'+
 '<button class="'+(active==='dashboard'?'active':'')+'" onclick="showDashboard()">Dashboard</button>'+
 (admin?'<button class="'+(active==='admin'?'active':'')+'" onclick="showAdmin()">Admin panel</button><button class="'+(active==='rewards'?'active':'')+'" onclick="showRewards()">Rewards</button><button class="'+(active==='holidays'?'active':'')+'" onclick="showHolidayCalendar()">Holidays</button><button class="'+(active==='audit'?'active':'')+'" onclick="showAuditLogs()">Audit logs</button><button class="'+(active==='reports'?'active':'')+'" onclick="showReports()">Reports</button><button class="'+(active==='settings'?'active':'')+'" onclick="showSettings()">Office setup</button>':
 '<button class="'+(active==='attendance'?'active':'')+'" onclick="showAttendance()">Check in/out</button><button class="'+(active==='face'?'active':'')+'" onclick="showFaceRegistration()">Face registration</button><button class="'+(active==='leave'?'active':'')+'" onclick="showLeave()">Leave</button>')+
 '<button class="'+(active==='alerts'?'active':'')+'" onclick="showAlerts()">Alerts and badges</button><button class="ghost" onclick="logout()">Logout '+user.name+'</button></div></aside><main>'+content+'</main></div>';
}
function pageHead(title,sub){return '<div class="topbar"><div><div class="kicker">Hem Associate Attendance</div><h2 class="title">'+title+'</h2><p class="sub">'+sub+'</p></div><div class="btnrow"><button class="secondary" onclick="showDashboard()">Refresh</button></div></div>'}
function showLogin(){stopCamera();app().innerHTML='<div class="loginwrap"><div class="login"><section class="hero"><div><div class="pill">Face verification</div><div class="pill">Geo-fence</div><div class="pill">Smart reports</div><h1>Attendance that feels fast, secure, and boardroom-ready.</h1><p>A modern dashboard for check-ins, leave, alerts, badges, reports, and office controls.</p></div><p>Please login with your credentials</p></section><section class="card"><h2>Sign in</h2><form onsubmit="login(event)"><label>Email</label><input id="email" type="email" name="new-email" autocomplete="off" required placeholder="Enter your email"><label>Password</label><input id="password" type="password" name="new-password" autocomplete="new-password" required placeholder="Enter your password"><button type="submit">Login</button><button type="button" class="secondary" onclick="showRegister()">Register employee</button></form></section></div></div>'}
async function login(e){e.preventDefault();let r=await api('/login',{email:document.getElementById('email').value,password:document.getElementById('password').value});if(r.success){user=r.user;showDashboard()}else alert('Login failed')}
function showRegister(){app().innerHTML='<div class="loginwrap"><section class="card" style="max-width:560px;width:100%"><h2>Employee registration</h2><form onsubmit="register(event)"><label>Name</label><input id="name" required><label>Email</label><input id="regemail" type="email" required><label>Department</label><input id="dept" required><label>Phone</label><input id="phone"><label>Password</label><input id="regpass" type="password" required><div class="btnrow"><button>Register</button><button type="button" class="secondary" onclick="showLogin()">Back</button></div></form></section></div>'}
async function register(e){e.preventDefault();let r=await api('/register',{name:document.getElementById('name').value,email:document.getElementById('regemail').value,dept:document.getElementById('dept').value,phone:document.getElementById('phone').value,password:document.getElementById('regpass').value});alert(r.message);if(r.success)showLogin()}
async function showDashboard(){if(user.role==='admin')return showAdmin();let d=await get('/analytics/'+user.id),heat=await get('/heatmap/'+user.id),anns=await get('/announcements'),work=await get('/work_summary/'+user.id),bal=await get('/leave_balance/'+user.id),chart=await get('/detailed_analytics/'+user.id),badges=await get('/badges/'+user.id);let leaveHtml=Object.keys(bal).map(k=>'<div class="box"><span>'+k+'</span><br><b>'+bal[k].remaining+'</b><small> / '+bal[k].total+' left</small></div>').join('');let chartHtml=chart.map(x=>'<div class="barrow"><span>'+x.label+'</span><div class="bar"><span style="width:'+Math.min(100,x.score)+'%"></span></div><b>'+x.score+'%</b></div>').join('');layout(pageHead('My dashboard','Personal work hours, leave balance, achievements, and smart tips.')+'<div class="grid stats"><div class="card stat"><h3>Attendance</h3><div class="value">'+d.attendance+'%</div><small>Recent 30 day coverage</small></div><div class="card stat"><h3>Work hours</h3><div class="value">'+work.work_hours+'</div><small>This month</small></div><div class="card stat"><h3>Overtime</h3><div class="value">'+work.overtime+'</div><small>Auto calculated</small></div><div class="card stat"><h3>Score</h3><div class="value">'+d.score+'%</div><small>Performance score</small></div></div><div class="grid two"><section class="card"><h3>Attendance heatmap</h3><div class="heatmap">'+heat.map(x=>'<div class="day '+x.status+'" title="'+x.date+'">'+x.day+'</div>').join('')+'</div><h3>Monthly performance</h3><div class="chart">'+chartHtml+'</div></section><section class="card"><h3>Leave balance</h3><div class="mini">'+leaveHtml+'</div><h3>Achievements</h3>'+(badges.length?badges.map(b=>'<span class="badge success">'+b+'</span>').join(''):'<p class="sub">Keep checking in to unlock achievements.</p>')+'<h3>Smart tips</h3><ul>'+d.tips.map(t=>'<li>'+t+'</li>').join('')+'</ul><div class="btnrow"><button onclick="showAttendance()">Check in/out</button><button class="secondary" onclick="showLeave()">Apply leave</button><button class="purple" onclick="downloadCertificate()">Certificate</button></div></section></div><section class="card" style="margin-top:18px"><h3>Announcements</h3>'+anns.map(a=>'<div class="record"><b>'+a.title+'</b> <span class="badge info">'+a.priority+'</span><br>'+a.content+'</div>').join('')+'</section>','dashboard')}
function startCamera(){if(stream)stopCamera();navigator.mediaDevices.getUserMedia({video:true}).then(s=>{stream=s;let v=document.getElementById('video');if(v){v.srcObject=s;v.play()}}).catch(err=>alert('Camera error: '+err.message))}
function stopCamera(){if(stream){stream.getTracks().forEach(t=>t.stop());stream=null}}
function capture(){let v=document.getElementById('video');if(!v||!v.videoWidth){alert('Start camera first');return null}let cn=document.getElementById('canvas');cn.width=v.videoWidth;cn.height=v.videoHeight;cn.getContext('2d').drawImage(v,0,0);return cn.toDataURL('image/jpeg')}
function cameraBlock(){return '<div class="video"><video id="video" autoplay playsinline></video><canvas id="canvas" style="display:none"></canvas><div class="face-status">Camera preview</div></div><div class="btnrow" style="margin-top:14px"><button onclick="startCamera()">Start camera</button><button class="secondary" onclick="stopCamera()">Stop camera</button></div>'}
function showFaceRegistration(){layout(pageHead('Face registration','Register a clear face profile for faster verified attendance.')+'<section class="card">'+cameraBlock()+'<div class="btnrow" style="margin-top:14px"><button onclick="captureAndRegister()">Capture and register</button></div><div id="result"></div></section>','face')}
async function captureAndRegister(){let img=capture();if(!img)return;let r=await api('/register_face',{user_id:user.id,face_image:img});alert(r.message);if(r.success)showDashboard()}
async function showAttendance(){let pos=await new Promise(resolve=>navigator.geolocation.getCurrentPosition(resolve,()=>resolve(null)));let lat=pos?pos.coords.latitude:28.6139,lon=pos?pos.coords.longitude:77.2090;let hist=await get('/history/'+user.id);layout(pageHead('Check in/out','Face verification with office-radius validation, plus a secure PIN fallback.')+'<div class="grid two"><section class="card"><div class="alert">Location: '+lat.toFixed(6)+', '+lon.toFixed(6)+'</div>'+cameraBlock()+'<div class="btnrow" style="margin-top:14px"><button onclick="verifyFace(\\'checkin\\','+lat+','+lon+')">Verify and check in</button><button class="dangerbtn" onclick="verifyFace(\\'checkout\\','+lat+','+lon+')">Verify and check out</button></div></section><section class="card"><h3>Secure PIN fallback</h3><p class="sub">Use only when camera verification is unavailable.</p><label>Today\\'s PIN</label><input id="pin"><div class="btnrow"><button onclick="pinAttendance(\\'checkin\\','+lat+','+lon+')">PIN check in</button><button class="secondary" onclick="pinAttendance(\\'checkout\\','+lat+','+lon+')">PIN check out</button></div></section></div><section class="card" style="margin-top:18px"><h3>Recent history</h3>'+historyTable(hist)+'</section>','attendance')}
function historyTable(rows){return '<table><thead><tr><th>Date</th><th>In</th><th>Out</th><th>Hours</th><th>OT</th><th>Method</th><th>Status</th></tr></thead><tbody>'+rows.map(h=>'<tr><td>'+h.date+'</td><td>'+h.check_in+'</td><td>'+(h.check_out||'-')+'</td><td>'+h.work_hours+'</td><td>'+h.overtime_hours+'</td><td>'+h.method+'</td><td>'+(h.face_verified?'<span class="badge success">Verified</span>':'<span class="badge warning">PIN/manual</span>')+'</td></tr>').join('')+'</tbody></table>'}
async function verifyFace(action,lat,lon){let img=capture();if(!img)return;let r=await api('/verify_face_attendance',{user_id:user.id,face_image:img,lat,lon,action,device_info:navigator.userAgent});alert(r.message);if(r.success){stopCamera();showAttendance()}}
async function pinAttendance(action,lat,lon){let r=await api('/pin_attendance',{user_id:user.id,pin:document.getElementById('pin').value,lat,lon,action,device_info:navigator.userAgent});alert(r.message);if(r.success)showAttendance()}
async function showLeave(){let data=await get('/leaves/'+user.id),bal=await get('/leave_balance/'+user.id);let leaveHtml=Object.keys(bal).map(k=>'<div class="box"><span>'+k+'</span><br><b>'+bal[k].remaining+'</b><small> / '+bal[k].total+' left</small></div>').join('');layout(pageHead('Leave management','Submit requests to admin and track remaining leave balance.')+'<div class="grid two"><section class="card"><h3>Remaining leaves</h3><div class="mini">'+leaveHtml+'</div><form onsubmit="applyLeave(event)" style="margin-top:18px"><label>Type</label><select id="leaveType"><option>Sick</option><option>Casual</option><option>Paid</option><option>Emergency</option><option>Work from home</option></select><label>Start date</label><input type="date" id="leaveStart" required><label>End date</label><input type="date" id="leaveEnd" required><label>Reason</label><textarea id="leaveReason" rows="4" required></textarea><button>Submit to admin</button></form></section><section class="card"><h3>My applications</h3>'+data.map(l=>'<div class="record"><b>'+l.type+'</b> <span class="badge '+(l.status==='approved'?'success':l.status==='rejected'?'danger':'warning')+'">'+l.status+'</span><br>'+l.start_date+' to '+l.end_date+' | '+l.days_count+' day(s)<br>'+l.reason+'</div>').join('')+'</section></div>','leave')}
async function applyLeave(e){e.preventDefault();let r=await api('/apply_leave',{user_id:user.id,name:user.name,type:document.getElementById('leaveType').value,start:document.getElementById('leaveStart').value,end:document.getElementById('leaveEnd').value,reason:document.getElementById('leaveReason').value});alert(r.message);if(r.success)showLeave()}
async function showAdmin(){let employees=await get('/users'),pending=await get('/pending_leaves'),stats=await get('/admin_stats'),anns=await get('/announcements'),reward=await get('/rewards');layout(pageHead('Admin panel','Approvals, announcements, rewards, attendance status, and secure controls.')+'<div class="grid stats"><div class="card stat"><h3>Employees</h3><div class="value">'+stats.total_employees+'</div></div><div class="card stat"><h3>Present today</h3><div class="value">'+stats.present_today+'</div></div><div class="card stat"><h3>Face registered</h3><div class="value">'+stats.face_registered+'</div></div><div class="card stat"><h3>Pending leaves</h3><div class="value">'+pending.length+'</div></div></div><div class="grid two"><section class="card"><h3>Top performers preview</h3>'+reward.candidates.slice(0,3).map((r,i)=>'<div class="record"><b>#'+(i+1)+' '+r.name+'</b><br>'+r.dept+' | Score '+r.score+'% | '+r.present_days+' present day(s)</div>').join('')+'<div class="btnrow"><button onclick="showRewards()">Open rewards</button><button class="secondary" onclick="showHolidayCalendar()">Holiday calendar</button></div><h3>Employees</h3>'+employees.map(e=>'<div class="record"><b>'+e.name+'</b><br>'+e.email+' | '+e.dept+'<br><span class="badge '+(e.has_face?'success':'danger')+'">'+(e.has_face?'Face registered':'No face')+'</span></div>').join('')+'</section><section class="card"><h3>Pending leave requests</h3>'+(pending.length?pending.map(l=>'<div class="record"><b>'+l.name+'</b> - '+l.type+'<br>'+l.start_date+' to '+l.end_date+' | '+l.days_count+' day(s)<br>'+l.reason+'<div class="btnrow"><button class="okbtn" onclick="approveLeave('+l.id+')">Approve</button><button class="dangerbtn" onclick="rejectLeave('+l.id+')">Reject</button></div></div>').join(''):'<p>No pending leave requests.</p>')+'</section></div><section class="card" style="margin-top:18px"><h3>Announcements</h3><form onsubmit="postAnnouncement(event)" class="grid three"><input id="anntitle" placeholder="Title" required><input id="anncontent" placeholder="Message" required><select id="annpriority"><option>Normal</option><option>High</option><option>Critical</option></select><button>Publish</button></form>'+anns.map(a=>'<div class="record"><b>'+a.title+'</b> <span class="badge info">'+a.priority+'</span><br>'+a.content+'</div>').join('')+'</section>','admin')}
async function approveLeave(id){let r=await api('/approve_leave',{id,approved_by:user.name});alert(r.message||'Leave approved');showAdmin()} async function rejectLeave(id){let r=await api('/reject_leave',{id,approved_by:user.name});alert(r.message||'Leave rejected');showAdmin()}
async function postAnnouncement(e){e.preventDefault();await api('/announcement',{title:document.getElementById('anntitle').value,content:document.getElementById('anncontent').value,priority:document.getElementById('annpriority').value,created_by:user.name});showAdmin()}
async function showRewards(){let r=await get('/rewards');layout(pageHead('Rewards system','Generate monthly rewards for top performers and notify employees.')+'<div class="grid two"><section class="card"><h3>Top candidates for '+r.month+'</h3>'+r.candidates.map((x,i)=>'<div class="record"><b>#'+(i+1)+' '+x.name+'</b><br>'+x.dept+' | Score '+x.score+'% | Present '+x.present_days+' | Late '+x.late_days+' | Overtime '+x.overtime+'</div>').join('')+'<button onclick="generateRewards()">Generate monthly rewards</button></section><section class="card"><h3>Awarded rewards</h3>'+(r.saved.length?r.saved.map(x=>'<div class="record"><b>'+x.title+'</b> <span class="badge success">'+x.points+' pts</span><br>'+x.name+' - '+x.dept+'<br>'+x.reason+'</div>').join(''):'<p>No rewards generated for this month yet.</p>')+'</section></div>','rewards')}
async function generateRewards(){let r=await api('/generate_rewards',{created_by:user.name});alert(r.message);showRewards()}
async function showHolidayCalendar(){let h=await get('/holidays');layout(pageHead('Holiday calendar','Pre-loaded Indian holidays with admin additions.')+'<div class="grid two"><section class="card"><h3>Add holiday</h3><form onsubmit="addHoliday(event)"><label>Date</label><input type="date" id="hdate" required><label>Name</label><input id="hname" required><label>Type</label><input id="htype" value="Public"><button>Add holiday</button></form></section><section class="card"><h3>Indian holiday list</h3>'+h.map(x=>'<div class="record"><b>'+x.date+'</b> <span class="badge info">'+x.type+'</span><br>'+x.name+'</div>').join('')+'</section></div>','holidays')}
async function showAuditLogs(){let logs=await get('/audit_logs');layout(pageHead('Audit logs','Track leave, attendance, reward, holiday, and certificate activity.')+'<section class="card"><table><thead><tr><th>Time</th><th>Actor</th><th>Action</th><th>Entity</th><th>Details</th></tr></thead><tbody>'+logs.map(l=>'<tr><td>'+l.timestamp+'</td><td>'+l.actor+'</td><td>'+l.action+'</td><td>'+l.entity+' #'+l.entity_id+'</td><td>'+l.details+'</td></tr>').join('')+'</tbody></table></section>','audit')}
function showReports(){layout(pageHead('Reports','Download Excel reports and backups.')+'<section class="card"><div class="btnrow"><button onclick="location.href=\\'/daily_report\\'">Daily report</button><button onclick="downloadMonthly()">Monthly report</button><button class="secondary" onclick="location.href=\\'/full_backup\\'">Full backup</button></div></section>','reports')}
function downloadMonthly(){let y=prompt('Year',new Date().getFullYear());if(!y)return;let m=prompt('Month (1-12)',new Date().getMonth()+1);if(!m)return;location.href='/monthly_report?year='+y+'&month='+m}
function downloadCertificate(){let y=new Date().getFullYear(),m=new Date().getMonth()+1;location.href='/certificate/'+user.id+'?year='+y+'&month='+m}
async function showSettings(){let p=await get('/active_pin');layout(pageHead('Office setup','Manage holidays and today\\'s secure PIN.')+'<div class="grid two"><section class="card"><h3>Secure PIN</h3><p class="sub">Current PIN expires: '+(p.expires_on||'No active PIN')+'</p><div class="value" style="font-size:40px;font-weight:900">'+(p.pin||'------')+'</div><button onclick="newPin()">Generate today\\'s PIN</button></section><section class="card"><h3>Add holiday</h3><form onsubmit="addHoliday(event)"><label>Date</label><input type="date" id="hdate" required><label>Name</label><input id="hname" required><label>Type</label><input id="htype" value="Public"><button>Add holiday</button></form></section></div>','settings')}
async function newPin(){let r=await api('/generate_pin',{created_by:user.name});alert('New PIN: '+r.pin);showSettings()} async function addHoliday(e){e.preventDefault();await api('/holiday',{date:document.getElementById('hdate').value,name:document.getElementById('hname').value,type:document.getElementById('htype').value});showSettings()}
async function showAlerts(){let alerts=await get('/alerts/'+user.id),badges=await get('/badges/'+user.id);layout(pageHead('Alerts and badges','Recognition, approvals, reminders, and achievements.')+'<div class="grid two"><section class="card"><h3>Unread alerts</h3>'+(alerts.length?alerts.map(a=>'<div class="record"><b>'+a.type+'</b><br>'+a.message+'<br><small>'+a.timestamp+'</small></div>').join(''):'<p>No unread alerts.</p>')+'<button class="secondary" onclick="markRead()">Mark all read</button></section><section class="card"><h3>Badges</h3>'+(badges.length?badges.map(b=>'<span class="badge success">'+b+'</span>').join(''):'<p>No badges yet.</p>')+'</section></div>','alerts')}
async function markRead(){await api('/mark_alerts_read',{user_id:user.id});showAlerts()}
function startVoiceCommand(){if(!recognition){alert('Speech recognition is not supported in this browser');return}recognition.start();alert('Listening...')}
async function processVoiceCommand(command){let r=await api('/voice_command',{command,user_id:user?user.id:1});alert(r.message);if(!user)return;if(r.action==='checkin'||r.action==='checkout')showAttendance();if(r.action==='leave')showLeave()}
function logout(){user=null;showLogin()}
showLogin();
</script>
</body>
</html>
"""


@app.get("/")
def root():
    return HTMLResponse(HTML)


@app.post("/register")
async def register(name: str = Form(), email: str = Form(), dept: str = Form(), phone: str = Form(""), password: str = Form()):
    try:
        code = "HEMM" + datetime.now().strftime("%y%m%d%H%M%S")
        c.execute(
            """INSERT INTO users (name, email, password, role, dept, employee_code, joining_date, phone)
               VALUES (?,?,?,?,?,?,?,?)""",
            (name, email, hash_password(password), "employee", dept, code, datetime.now().strftime("%Y-%m-%d"), phone),
        )
        conn.commit()
        c.execute("SELECT id FROM users WHERE email=?", (email,))
        new_user = c.fetchone()
        if new_user:
            ensure_leave_balance(new_user[0])
            log_action("self-service", "REGISTER_EMPLOYEE", "users", new_user[0], email)
        return {"success": True, "message": "Registration successful. Please login and register your face."}
    except sqlite3.IntegrityError:
        return {"success": False, "message": "Email already exists"}
    except Exception as exc:
        return {"success": False, "message": f"Error: {exc}"}


@app.post("/login")
async def login(email: str = Form(), password: str = Form()):
    c.execute(
        "SELECT id, name, email, role, dept, face_photo_path FROM users WHERE email=? AND password=?",
        (email, hash_password(password)),
    )
    user = c.fetchone()
    if user:
        return {
            "success": True,
            "user": {
                "id": user[0],
                "name": user[1],
                "email": user[2],
                "role": user[3],
                "dept": user[4],
                "has_face": user[5] is not None,
            },
        }
    return {"success": False}


@app.post("/register_face")
async def register_face(user_id: int = Form(), face_image: str = Form()):
    try:
        img = decode_base64_image(face_image)
        if img is None:
            return {"success": False, "message": "Could not decode image"}
        face_roi, message = find_single_face(img)
        if face_roi is None:
            return {"success": False, "message": message}
        encoding = get_face_encoding(face_roi)
        if not encoding:
            return {"success": False, "message": "Could not generate face encoding. Try brighter lighting."}

        face_path = os.path.join(FACE_DATA_DIR, f"user_{user_id}.jpg")
        encoding_path = os.path.join(FACE_DATA_DIR, f"user_{user_id}_encoding.json")
        cv2.imwrite(face_path, face_roi)
        with open(encoding_path, "w", encoding="utf-8") as f:
            json.dump(encoding, f)

        c.execute("UPDATE users SET face_photo_path=?, face_encoding=? WHERE id=?", (face_path, encoding_path, user_id))
        conn.commit()
        create_alert(user_id, "Achievement", "Face profile registered successfully.")
        return {"success": True, "message": "Face registered successfully."}
    except Exception as exc:
        return {"success": False, "message": f"Error: {exc}"}


@app.post("/verify_face_attendance")
async def verify_face_attendance(
    user_id: int = Form(),
    face_image: str = Form(),
    lat: float = Form(0),
    lon: float = Form(0),
    device_info: str = Form(""),
    action: str = Form(),
):
    try:
        encoding_path = os.path.join(FACE_DATA_DIR, f"user_{user_id}_encoding.json")
        if not os.path.exists(encoding_path):
            return {"success": False, "message": "Face not registered. Please register your face first."}
        img = decode_base64_image(face_image)
        if img is None:
            return {"success": False, "message": "Could not decode image"}
        current_face, message = find_single_face(img)
        if current_face is None:
            return {"success": False, "message": message}
        current_encoding = get_face_encoding(current_face)
        if not current_encoding:
            return {"success": False, "message": "Could not process face. Try again."}
        with open(encoding_path, "r", encoding="utf-8") as f:
            stored_encoding = json.load(f)
        match_score = compare_faces(current_encoding, stored_encoding)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        face_log_path = os.path.join(FACE_DATA_DIR, f"face_log_{user_id}_{timestamp}.jpg")
        cv2.imwrite(face_log_path, current_face)
        c.execute(
            "INSERT INTO face_logs (user_id, timestamp, match_score, image_path, status) VALUES (?,?,?,?,?)",
            (
                user_id,
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                match_score,
                face_log_path,
                "verified" if match_score >= 0.45 else "failed",
            ),
        )
        conn.commit()

        if match_score < 0.45:
            return {"success": False, "message": f"Face verification failed. Match score: {match_score:.2%}."}

        return record_attendance(user_id, action, lat, lon, device_info, match_score, "face")
    except Exception as exc:
        return {"success": False, "message": f"Verification error: {exc}"}


def record_attendance(user_id, action, lat, lon, device_info, match_score=0, method="pin"):
    today = datetime.now().strftime("%Y-%m-%d")
    now = datetime.now().strftime("%H:%M:%S")
    is_location_valid, distance = check_location(lat, lon)

    if action == "checkin":
        c.execute("SELECT id FROM attendance WHERE user_id=? AND date=?", (user_id, today))
        if c.fetchone():
            return {"success": False, "message": "Already checked in today."}
        c.execute("SELECT name FROM holidays WHERE date=?", (today,))
        holiday = c.fetchone()
        if holiday:
            create_alert(user_id, "Holiday", f"Today is {holiday[0]}. Check-in was still recorded.")
        c.execute(
            """INSERT INTO attendance
               (user_id, date, check_in, lat, lon, face_verified, location_valid, face_match_score, device_info, method)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (user_id, today, now, lat, lon, 1 if method == "face" else 0, 1 if is_location_valid else 0, match_score, device_info, method),
        )
        conn.commit()
        log_action(f"user:{user_id}", "CHECK_IN", "attendance", today, f"method={method}, location_valid={is_location_valid}")
        if now <= "09:00:00":
            create_alert(user_id, "Achievement", "Early check-in recorded before 9:00 AM.")
        location_msg = "Location verified" if is_location_valid else f"Location is {distance:.0f}m from office"
        return {"success": True, "message": f"Check-in successful. {location_msg}. Method: {method}."}

    if action == "checkout":
        c.execute(
            """UPDATE attendance SET check_out=?, device_info=?
               WHERE user_id=? AND date=? AND check_out IS NULL""",
            (now, device_info, user_id, today),
        )
        conn.commit()
        if c.rowcount == 0:
            return {"success": False, "message": "No open check-in found for today."}
        c.execute("SELECT check_in FROM attendance WHERE user_id=? AND date=?", (user_id, today))
        check_in = c.fetchone()[0]
        hours_worked = calculate_work_hours(check_in, now)
        overtime = max(0, hours_worked - 9)
        c.execute("UPDATE attendance SET overtime_hours=?, work_hours=? WHERE user_id=? AND date=?", (round(overtime, 2), hours_worked, user_id, today))
        conn.commit()
        log_action(f"user:{user_id}", "CHECK_OUT", "attendance", today, f"hours={hours_worked}, overtime={round(overtime, 2)}")
        extra = f" Overtime: {overtime:.1f} hours." if overtime else ""
        return {"success": True, "message": f"Check-out successful. Hours worked: {hours_worked:.1f}.{extra}"}

    return {"success": False, "message": "Invalid action."}


@app.post("/pin_attendance")
async def pin_attendance(
    user_id: int = Form(),
    pin: str = Form(),
    lat: float = Form(0),
    lon: float = Form(0),
    device_info: str = Form(""),
    action: str = Form(),
):
    active = get_active_pin()
    if not active or active[0] != pin.strip():
        return {"success": False, "message": "Invalid or expired PIN."}
    create_alert(user_id, "Security", "Attendance was recorded using secure PIN fallback.")
    return record_attendance(user_id, action, lat, lon, device_info, 0, "pin")


@app.post("/generate_pin")
async def generate_pin(created_by: str = Form("admin")):
    pin, expires = generate_daily_pin(created_by)
    return {"success": True, "pin": pin, "expires_on": expires}


@app.get("/active_pin")
async def active_pin():
    row = get_active_pin()
    if not row:
        return {"pin": None, "expires_on": None}
    return {"pin": row[0], "expires_on": row[1]}


@app.post("/voice_command")
async def voice_command(command: str = Form(), user_id: int = Form()):
    return process_voice_command(command, user_id)


@app.get("/alerts/{user_id}")
async def get_alerts(user_id: int):
    c.execute(
        "SELECT id, type, message, timestamp FROM alerts_log WHERE user_id=? AND is_read=0 ORDER BY timestamp DESC",
        (user_id,),
    )
    return [{"id": a[0], "type": a[1], "message": a[2], "timestamp": a[3]} for a in c.fetchall()]


@app.post("/mark_alerts_read")
async def mark_alerts_read(user_id: int = Form()):
    c.execute("UPDATE alerts_log SET is_read=1 WHERE user_id=?", (user_id,))
    conn.commit()
    return {"success": True}


@app.get("/badges/{user_id}")
async def get_badges(user_id: int):
    return update_employee_badges(user_id)


@app.get("/history/{user_id}")
async def history(user_id: int):
    c.execute(
        """SELECT date, check_in, check_out, lat, lon, face_verified, face_match_score, method, work_hours, overtime_hours
           FROM attendance WHERE user_id=? ORDER BY date DESC LIMIT 30""",
        (user_id,),
    )
    rows = c.fetchall()
    return [
        {
            "date": r[0],
            "check_in": r[1],
            "check_out": r[2],
            "location_valid": check_location(r[3], r[4])[0] if r[3] and r[4] else False,
            "face_verified": r[5] == 1,
            "face_match_score": r[6] or 0,
            "method": r[7] or "face",
            "work_hours": r[8] or calculate_work_hours(r[1], r[2]),
            "overtime_hours": r[9] or 0,
        }
        for r in rows
    ]


@app.get("/heatmap/{user_id}")
async def heatmap(user_id: int):
    today = datetime.now().date()
    start = today.replace(day=1)
    c.execute("SELECT date, check_in FROM attendance WHERE user_id=? AND date>=?", (user_id, start.strftime("%Y-%m-%d")))
    present = {r[0]: r[1] for r in c.fetchall()}
    days = []
    for day in range(1, calendar.monthrange(today.year, today.month)[1] + 1):
        d = today.replace(day=day)
        key = d.strftime("%Y-%m-%d")
        if key in present:
            status = "late" if present[key] and present[key] > "09:15:00" else "present"
        elif d <= today and d.weekday() != 6:
            status = "missed"
        else:
            status = ""
        days.append({"date": key, "day": day, "status": status})
    return days


@app.post("/apply_leave")
async def apply_leave(user_id: int = Form(), name: str = Form(), type: str = Form(), start: str = Form(), end: str = Form(), reason: str = Form()):
    try:
        days_count = leave_days(start, end)
    except ValueError as exc:
        return {"success": False, "message": str(exc)}

    balances = get_leave_summary(user_id)
    if type in balances and days_count > balances[type]["remaining"]:
        return {"success": False, "message": f"Only {balances[type]['remaining']} {type} leave day(s) remaining."}

    c.execute(
        """INSERT INTO leaves (user_id, name, type, start_date, end_date, reason, status, applied_on, days_count)
           VALUES (?,?,?,?,?,?,?,?,?)""",
        (user_id, name, type, start, end, reason, "pending", datetime.now().strftime("%Y-%m-%d %H:%M:%S"), days_count),
    )
    conn.commit()
    leave_id = c.lastrowid
    log_action(name, "APPLY_LEAVE", "leaves", leave_id, f"{type}: {start} to {end}, {days_count} day(s)")
    c.execute("SELECT email FROM users WHERE role='admin' LIMIT 1")
    admin_email = c.fetchone()
    if admin_email:
        send_email_alert(admin_email[0], "New Leave Request", f"New leave request from {name}<br>Type: {type}<br>Dates: {start} to {end}<br>Reason: {reason}")
    return {"success": True, "message": "Leave request submitted to admin for approval."}


@app.get("/leaves/{user_id}")
async def get_leaves(user_id: int):
    c.execute("SELECT type, start_date, end_date, reason, status, days_count FROM leaves WHERE user_id=? ORDER BY id DESC", (user_id,))
    return [{"type": r[0], "start_date": r[1], "end_date": r[2], "reason": r[3], "status": r[4], "days_count": r[5] or 1} for r in c.fetchall()]


@app.get("/leave_balance/{user_id}")
async def leave_balance(user_id: int):
    return get_leave_summary(user_id)


@app.get("/users")
async def get_users():
    c.execute("SELECT id, name, email, dept, role, face_photo_path FROM users WHERE role='employee' ORDER BY name")
    return [{"id": r[0], "name": r[1], "email": r[2], "dept": r[3], "role": r[4], "has_face": r[5] is not None} for r in c.fetchall()]


@app.get("/pending_leaves")
async def pending_leaves():
    c.execute("SELECT id, user_id, name, type, start_date, end_date, reason, days_count FROM leaves WHERE status='pending' ORDER BY id DESC")
    return [{"id": r[0], "user_id": r[1], "name": r[2], "type": r[3], "start_date": r[4], "end_date": r[5], "reason": r[6], "days_count": r[7] or 1} for r in c.fetchall()]


@app.post("/approve_leave")
async def approve_leave(id: int = Form(), approved_by: str = Form("Admin")):
    c.execute("SELECT user_id, name, type, days_count FROM leaves WHERE id=? AND status='pending'", (id,))
    leave = c.fetchone()
    if not leave:
        return {"success": False, "message": "Leave request not found or already processed."}
    user_id, name, leave_type, days_count = leave
    ensure_leave_balance(user_id)
    used_col = leave_column_for_type(leave_type)
    if used_col:
        c.execute(f"UPDATE leave_balances SET {used_col}={used_col}+?, updated_on=? WHERE user_id=?", (days_count or 1, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), user_id))
    c.execute("UPDATE leaves SET status='approved', approved_by=?, approved_on=? WHERE id=?", (approved_by, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), id))
    conn.commit()
    create_alert(user_id, "Leave", "Your leave request has been approved.")
    c.execute("SELECT email FROM users WHERE id=?", (user_id,))
    email = c.fetchone()
    if email:
        send_email_alert(email[0], "Leave Approved", f"Dear {name},<br>Your {leave_type} leave has been approved.")
    log_action(approved_by, "APPROVE_LEAVE", "leaves", id, f"{name} - {leave_type}")
    return {"success": True, "message": "Leave approved."}


@app.post("/reject_leave")
async def reject_leave(id: int = Form(), approved_by: str = Form("Admin")):
    c.execute("UPDATE leaves SET status='rejected', approved_by=?, approved_on=? WHERE id=?", (approved_by, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), id))
    conn.commit()
    c.execute("SELECT user_id FROM leaves WHERE id=?", (id,))
    result = c.fetchone()
    if result:
        create_alert(result[0], "Leave", "Your leave request has been rejected.")
    log_action(approved_by, "REJECT_LEAVE", "leaves", id, "")
    return {"success": True, "message": "Leave rejected."}


@app.get("/admin_stats")
async def admin_stats():
    today = datetime.now().strftime("%Y-%m-%d")
    c.execute("SELECT COUNT(*) FROM users WHERE role='employee' AND face_photo_path IS NOT NULL")
    face_registered = c.fetchone()[0]
    c.execute("SELECT COUNT(*) FROM users WHERE role='employee'")
    total_employees = c.fetchone()[0]
    c.execute("SELECT COUNT(DISTINCT user_id) FROM attendance WHERE date=?", (today,))
    present_today = c.fetchone()[0]
    return {"face_registered": face_registered, "total_employees": total_employees, "present_today": present_today}


@app.get("/analytics/{user_id}")
async def analytics(user_id: int):
    c.execute("SELECT date, check_in, face_verified, face_match_score FROM attendance WHERE user_id=? ORDER BY date DESC LIMIT 30", (user_id,))
    rows = c.fetchall()
    total = len(rows)
    if total == 0:
        return {"attendance": 0, "punctuality": 0, "score": 0, "face_quality": 0, "tips": ["Start checking in today to track your performance."]}
    on_time = sum(1 for r in rows if r[1] and r[1] <= "09:15:00")
    face_verified_count = sum(1 for r in rows if r[2])
    face_scores = [r[3] for r in rows if r[3]]
    attendance_rate = min(100, (total / 30) * 100)
    punctuality_rate = (on_time / total) * 100
    face_rate = (face_verified_count / total) * 100
    face_quality = (sum(face_scores) / len(face_scores) * 100) if face_scores else 0
    score = attendance_rate * 0.45 + punctuality_rate * 0.30 + face_rate * 0.15 + min(face_quality, 100) * 0.10
    return {
        "attendance": round(attendance_rate),
        "punctuality": round(punctuality_rate),
        "score": round(score),
        "face_quality": round(face_quality),
        "tips": generate_smart_insights(user_id),
    }


@app.get("/detailed_analytics/{user_id}")
async def detailed_analytics(user_id: int):
    now = datetime.now()
    months = []
    for offset in range(5, -1, -1):
        month = now.month - offset
        year = now.year
        while month <= 0:
            month += 12
            year -= 1
        metrics = employee_month_metrics(user_id, year, month)
        months.append(
            {
                "label": calendar.month_abbr[month],
                "present_days": metrics["present_days"],
                "late_days": metrics["late_days"],
                "work_hours": metrics["work_hours"],
                "overtime": metrics["overtime"],
                "score": metrics["score"],
            }
        )
    return months


@app.get("/work_summary/{user_id}")
async def work_summary(user_id: int):
    now = datetime.now()
    metrics = employee_month_metrics(user_id, now.year, now.month)
    c.execute(
        """SELECT date, check_in, check_out, work_hours, overtime_hours
           FROM attendance WHERE user_id=? ORDER BY date DESC LIMIT 7""",
        (user_id,),
    )
    recent = [
        {
            "date": r[0],
            "check_in": r[1],
            "check_out": r[2],
            "work_hours": r[3] or calculate_work_hours(r[1], r[2]),
            "overtime_hours": r[4] or 0,
        }
        for r in c.fetchall()
    ]
    return {"month": month_key(), **metrics, "recent": recent}


@app.get("/rewards")
async def rewards(year: int = None, month: int = None):
    key = month_key(year, month)
    c.execute(
        """SELECT r.id, r.month, r.title, r.points, r.reason, r.created_on, u.name, u.dept
           FROM rewards r JOIN users u ON r.user_id=u.id
           WHERE r.month=? ORDER BY r.points DESC, r.id ASC""",
        (key,),
    )
    saved = [
        {"id": r[0], "month": r[1], "title": r[2], "points": r[3], "reason": r[4], "created_on": r[5], "name": r[6], "dept": r[7]}
        for r in c.fetchall()
    ]
    return {"month": key, "saved": saved, "candidates": reward_candidates(year, month)[:5]}


@app.post("/generate_rewards")
async def generate_rewards(year: str = Form(""), month: str = Form(""), created_by: str = Form("Admin")):
    year_value = int(year) if year else None
    month_value = int(month) if month else None
    winners = award_monthly_rewards(year_value, month_value, created_by)
    return {"success": True, "message": "Monthly rewards generated.", "winners": winners}


@app.get("/audit_logs")
async def audit_logs():
    c.execute(
        "SELECT actor, action, entity, entity_id, details, timestamp FROM audit_logs ORDER BY id DESC LIMIT 80"
    )
    return [
        {"actor": r[0], "action": r[1], "entity": r[2], "entity_id": r[3], "details": r[4], "timestamp": r[5]}
        for r in c.fetchall()
    ]


@app.get("/announcements")
async def announcements():
    c.execute("SELECT title, content, created_by, created_on, priority FROM announcements ORDER BY id DESC LIMIT 8")
    rows = c.fetchall()
    return [{"title": r[0], "content": r[1], "created_by": r[2], "created_on": r[3], "priority": r[4]} for r in rows]


@app.post("/announcement")
async def announcement(title: str = Form(), content: str = Form(), priority: str = Form("Normal"), created_by: str = Form("admin")):
    c.execute(
        "INSERT INTO announcements (title, content, created_by, created_on, priority) VALUES (?,?,?,?,?)",
        (title, content, created_by, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), priority),
    )
    conn.commit()
    c.execute("SELECT id FROM users WHERE role='employee'")
    for (user_id,) in c.fetchall():
        create_alert(user_id, "Announcement", title)
    return {"success": True}


@app.post("/holiday")
async def holiday(date: str = Form(), name: str = Form(), type: str = Form("Public")):
    c.execute("INSERT OR REPLACE INTO holidays (date, name, type) VALUES (?,?,?)", (date, name, type))
    conn.commit()
    log_action("Admin", "UPSERT_HOLIDAY", "holidays", date, name)
    return {"success": True}


@app.get("/holidays")
async def holidays():
    c.execute("SELECT date, name, type FROM holidays ORDER BY date")
    return [{"date": r[0], "name": r[1], "type": r[2]} for r in c.fetchall()]


@app.get("/certificate/{user_id}")
async def certificate(user_id: int, year: int = None, month: int = None):
    now = datetime.now()
    year = year or now.year
    month = month or now.month
    c.execute("SELECT name, dept, employee_code FROM users WHERE id=?", (user_id,))
    user = c.fetchone()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    metrics = employee_month_metrics(user_id, year, month)
    filename = f"certificate_{user_id}_{year}_{month:02d}.html"
    filepath = os.path.join(EXPORT_DIR, filename)
    html = f"""<!DOCTYPE html>
<html><head><title>Attendance Certificate</title>
<style>
body{{font-family:Segoe UI,Arial,sans-serif;background:#f4f7fb;padding:40px;color:#172033}}
.cert{{max-width:900px;margin:auto;background:white;border:12px solid #0f766e;padding:54px;text-align:center;box-shadow:0 20px 60px #0002}}
h1{{font-size:42px;margin:0;color:#0f766e}} h2{{font-size:34px;margin:18px 0 6px}} .grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-top:30px}}
.box{{border:1px solid #d9e2ee;border-radius:10px;padding:16px}} .value{{font-size:28px;font-weight:900;color:#2563eb}}
</style></head><body><section class="cert">
<h1>Monthly Attendance Certificate</h1>
<p>This certifies the attendance performance of</p>
<h2>{user[0]}</h2><p>{user[1]} | {user[2] or 'Employee'}</p>
<p>For {calendar.month_name[month]} {year}</p>
<div class="grid">
<div class="box"><div class="value">{metrics['present_days']}</div><div>Present Days</div></div>
<div class="box"><div class="value">{metrics['work_hours']}</div><div>Work Hours</div></div>
<div class="box"><div class="value">{metrics['overtime']}</div><div>Overtime</div></div>
<div class="box"><div class="value">{metrics['score']}%</div><div>Performance</div></div>
</div>
<p style="margin-top:40px">Generated by Hemm Smart Attendance on {datetime.now().strftime('%Y-%m-%d')}</p>
</section></body></html>"""
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(html)
    log_action(f"user:{user_id}", "DOWNLOAD_CERTIFICATE", "certificate", filename, f"{year}-{month:02d}")
    return FileResponse(filepath, media_type="text/html", filename=filename)


@app.get("/full_backup")
async def full_backup():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"full_backup_{timestamp}.xlsx"
    filepath = os.path.join(EXPORT_DIR, filename)
    export_comprehensive_report(filepath, datetime.now().year, datetime.now().month)
    return FileResponse(filepath, media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", filename=filename)


@app.get("/daily_report")
async def daily_report():
    today = datetime.now().strftime("%Y-%m-%d")
    filename = f"daily_attendance_{today}.xlsx"
    filepath = os.path.join(EXPORT_DIR, filename)
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = f"Attendance_{today}"
    ws.append(["Employee Name", "Department", "Check In", "Check Out", "Work Hours", "Overtime", "Face Verified", "Location Valid", "Method"])
    c.execute(
        """SELECT u.name, u.dept, a.check_in, a.check_out, a.work_hours, a.overtime_hours, a.face_verified, a.location_valid, a.method
           FROM attendance a JOIN users u ON a.user_id = u.id WHERE a.date = ?""",
        (today,),
    )
    for row in c.fetchall():
        ws.append(list(row))
    for cell in ws[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="2563EB")
    wb.save(filepath)
    return FileResponse(filepath, media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", filename=filename)


@app.get("/monthly_report")
async def monthly_report(year: int, month: int):
    if month < 1 or month > 12:
        raise HTTPException(status_code=400, detail="Month must be between 1 and 12")

    try:
        output = BytesIO()
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = f"{year}-{month:02d}"

        # ✅ HEADERS UPDATED
        ws.append([
            "Employee Name", "Department", "Date",
            "Check In", "Check Out",
            "Work Hours", "Overtime",
            "Face Verified", "Location Valid", "Method",
            "Present Days", "Absent Days"
        ])

        # ✅ TOTAL WORKING DAYS
        total_working_days = working_days_in_month(year, month)

        # ✅ GET ALL EMPLOYEES
        c.execute("SELECT id, name, dept FROM users WHERE role='employee'")
        employees = c.fetchall()

        for emp_id, name, dept in employees:

            # ✅ GET ATTENDANCE RECORDS
            c.execute(
                """
                SELECT date, check_in, check_out,
                       work_hours, overtime_hours,
                       face_verified, location_valid, method
                FROM attendance
                WHERE user_id=? AND strftime('%m', date)=? AND strftime('%Y', date)=?
                ORDER BY date
                """,
                (emp_id, f"{month:02d}", str(year)),
            )

            records = c.fetchall()

            present_days = len(records)
            absent_days = max(0, total_working_days - present_days)

            # ✅ IF NO RECORDS → still show employee
            if not records:
                ws.append([
                    name, dept, "-",
                    "-", "-", 0, 0,
                    "No", "No", "-",
                    present_days, absent_days
                ])
                continue

            # ✅ ADD ROWS
            for r in records:
                ws.append([
                    name,
                    dept,
                    r[0],  # date
                    r[1],  # check in
                    r[2] or "-",
                    r[3] or calculate_work_hours(r[1], r[2]),
                    r[4] or 0,
                    "Yes" if r[5] else "No",
                    "Yes" if r[6] else "No",
                    r[7] or "face",
                    present_days,
                    absent_days
                ])

        # ✅ STYLE HEADER
        for cell in ws[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="2563EB")

        # AUTO WIDTH
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = 20

        wb.save(output)
        output.seek(0)

        return StreamingResponse(
            output,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={
                "Content-Disposition": f"attachment; filename=monthly_detailed_{year}_{month}.xlsx"
            }
        )

    except Exception as e:
        print("Monthly Report Error:", e)
        return {"success": False, "error": str(e)}
def seed_data():
    c.execute("SELECT id FROM users WHERE email='admin@hemm.com'")
    if not c.fetchone():
        c.execute(
            "INSERT INTO users (name, email, password, role, dept, employee_code, joining_date) VALUES (?,?,?,?,?,?,?)",
            ("Admin", "admin@hemm.com", hash_password("admin123"), "admin", "IT", "ADMIN001", datetime.now().strftime("%Y-%m-%d")),
        )
        c.execute(
            "INSERT INTO users (name, email, password, role, dept, employee_code, joining_date) VALUES (?,?,?,?,?,?,?)",
            ("John Doe", "john@hemm.com", hash_password("emp123"), "employee", "Engineering", "HEMM001", datetime.now().strftime("%Y-%m-%d")),
        )
        c.execute(
            "INSERT INTO users (name, email, password, role, dept, employee_code, joining_date) VALUES (?,?,?,?,?,?,?)",
            ("Jane Smith", "jane@hemm.com", hash_password("emp123"), "employee", "HR", "HEMM002", datetime.now().strftime("%Y-%m-%d")),
        )
    c.execute("SELECT id FROM announcements")
    if not c.fetchone():
        c.execute(
            "INSERT INTO announcements (title, content, created_by, created_on, priority) VALUES (?,?,?,?,?)",
            ("Welcome to Smart Attendance", "Face attendance, secure PIN fallback, alerts, heatmaps, and Excel reports are ready.", "System", datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "High"),
        )
    if not get_active_pin():
        generate_daily_pin("system")
    indian_holidays = [
        ("2026-01-26", "Republic Day", "National"),
        ("2026-03-04", "Holi", "Festival"),
        ("2026-03-21", "Eid ul-Fitr", "Festival"),
        ("2026-04-03", "Good Friday", "Festival"),
        ("2026-05-01", "Maharashtra Day / Labour Day", "Public"),
        ("2026-08-15", "Independence Day", "National"),
        ("2026-08-26", "Onam", "Festival"),
        ("2026-09-04", "Janmashtami", "Festival"),
        ("2026-10-02", "Gandhi Jayanti", "National"),
        ("2026-10-20", "Dussehra", "Festival"),
        ("2026-11-08", "Diwali", "Festival"),
        ("2026-11-24", "Guru Nanak Jayanti", "Festival"),
        ("2026-12-25", "Christmas", "Festival"),
    ]
    for holiday_date, holiday_name, holiday_type in indian_holidays:
        c.execute(
            "INSERT OR IGNORE INTO holidays (date, name, type) VALUES (?,?,?)",
            (holiday_date, holiday_name, holiday_type),
        )
    c.execute("SELECT id FROM users WHERE role='employee'")
    for (user_id,) in c.fetchall():
        ensure_leave_balance(user_id)
    conn.commit()


seed_data()
atexit.register(lambda: scheduler.shutdown(wait=False))


if __name__ == "__main__":
    print("Hem Associate Attendance is running...")
    print("\nOpen: http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000)

