from flask import Flask, render_template, request, redirect, url_for, session
import sqlite3
import joblib

app = Flask(__name__)
app.secret_key = "admin123"

# Load trained models
type_model = joblib.load("model/ticket_type_model.pkl")
priority_model = joblib.load("model/ticket_priority_model.pkl")

def init_db():
    conn = sqlite3.connect("database.db")
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS tickets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            email TEXT,
            branch TEXT,
            product TEXT,
            subject TEXT,
            description TEXT,
            category TEXT,
            priority TEXT,
            status TEXT
        )
    """)

    conn.commit()
    conn.close()

def predict_category_and_priority(subject, description, product):
    text = subject + " " + description + " " + product

    category = type_model.predict([text])[0]
    priority = priority_model.predict([text])[0]

    return category, priority

@app.route("/")
def landing():
    return render_template("landing.html")

@app.route("/add-ticket", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        name = request.form.get("name")
        email = request.form.get("email")
        branch = request.form.get("branch")
        product = request.form.get("product")
        subject = request.form.get("subject")
        description = request.form.get("description")

        category, priority = predict_category_and_priority(subject, description, product)

        conn = sqlite3.connect("database.db")
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO tickets (name, email, branch, product, subject, description, category, priority, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (name, email, branch, product, subject, description, category, priority, "Open"))

        conn.commit()
        conn.close()

        return render_template(
            "success.html",
            category=category,
            priority=priority
        )

    return render_template("index.html")

@app.route("/admin-login", methods=["GET", "POST"])
def admin_login():
    error = None

    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")

        if username == "admin" and password == "admin123":
            session["admin_logged_in"] = True
            return redirect(url_for("dashboard"))
        else:
            error = "Invalid username or password"

    return render_template("admin_login.html", error=error)

@app.route("/logout")
def logout():
    session.pop("admin_logged_in", None)
    return redirect(url_for("landing"))

@app.route("/dashboard")
def dashboard():
    if not session.get("admin_logged_in"):
        return redirect(url_for("admin_login"))
    conn = sqlite3.connect("database.db")
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM tickets")
    tickets = cursor.fetchall()

    # Priority sorting: High → Medium → Low
    priority_order = {"High": 1, "Medium": 2, "Low": 3}

    tickets = sorted(
        tickets,
        key=lambda x: (priority_order.get(x[8], 4), -x[0])
    )

    conn.close()

    total_tickets = len(tickets)
    open_tickets = len([t for t in tickets if t[9] == "Open"])
    high_priority_tickets = len([t for t in tickets if t[8] == "High"])

    return render_template(
        "dashboard.html",
        tickets=tickets,
        total_tickets=total_tickets,
        open_tickets=open_tickets,
        high_priority_tickets=high_priority_tickets
    )

if __name__ == "__main__":
    init_db()
    app.run(debug=True)