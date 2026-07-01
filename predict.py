from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# ===============================
# Load Model
# ===============================

model = joblib.load("model.pkl")

# ===============================
# Prediction Labels
# ===============================

labels = {
    0: "Healthy",
    1: "Maintenance Required",
    2: "Critical Failure"
}

recommendations = {
    0: "System operating normally. No maintenance required.",
    1: "Schedule preventive maintenance soon.",
    2: "Immediate inspection required. Stop the equipment if necessary."
}

colors = {
    0: "#28a745",
    1: "#ffc107",
    2: "#dc3545"
}

overall_risk_timeframe = {
    0: "Low risk. Routine monitoring is sufficient (next check in 30+ days).",
    1: "Moderate risk. Failure possible within 1-3 weeks if untreated.",
    2: "High risk. Failure possible within 24-72 hours. Act immediately."
}

# ===============================
# Root Cause Analysis Rules
# ===============================
# For each sensor/parameter we define:
#   category        -> grouping used in the UI
#   unit             -> display unit
#   direction        -> "high_bad" (higher value = worse), "low_bad" (lower value = worse)
#   healthy_max/min  -> boundary between Healthy and Warning
#   critical_max/min -> boundary between Warning and Critical
#   issue            -> human readable explanation of what a high/low reading means
#   action           -> recommended corrective action
#   timeframe        -> {"Warning": "...", "Critical": "..."} estimated time-to-failure window

THRESHOLDS = {
    "NOx_ppm": {
        "category": "Gas & Emission", "unit": "ppm", "direction": "high_bad",
        "healthy_max": 30, "critical_max": 80,
        "issue": "Elevated NOx typically indicates incomplete/high-temperature combustion or exhaust system leaks.",
        "action": "Inspect combustion chamber, air-fuel ratio and exhaust after-treatment system.",
        "timeframe": {"Warning": "2-4 weeks", "Critical": "3-5 days"}
    },
    "SOx_ppm": {
        "category": "Gas & Emission", "unit": "ppm", "direction": "high_bad",
        "healthy_max": 15, "critical_max": 45,
        "issue": "High SOx suggests poor fuel quality or sulfur scrubber degradation.",
        "action": "Check fuel quality and scrubber/filter condition.",
        "timeframe": {"Warning": "3-4 weeks", "Critical": "1 week"}
    },
    "CO_ppm": {
        "category": "Gas & Emission", "unit": "ppm", "direction": "high_bad",
        "healthy_max": 8, "critical_max": 25,
        "issue": "Rising CO points to incomplete combustion, often from restricted air intake or dirty burners/injectors.",
        "action": "Clean/inspect air intake, burners and injectors.",
        "timeframe": {"Warning": "2-3 weeks", "Critical": "1-3 days"}
    },
    "CO2_ppm": {
        "category": "Gas & Emission", "unit": "ppm", "direction": "high_bad",
        "healthy_max": 550, "critical_max": 900,
        "issue": "Elevated CO2 can indicate ventilation problems or excessive fuel consumption relative to load.",
        "action": "Check ventilation systems and combustion efficiency.",
        "timeframe": {"Warning": "3-4 weeks", "Critical": "1 week"}
    },
    "H2S_ppm": {
        "category": "Gas & Emission", "unit": "ppm", "direction": "high_bad",
        "healthy_max": 4, "critical_max": 14,
        "issue": "H2S buildup usually signals seal/gasket leaks or process fluid contamination.",
        "action": "Inspect seals, gaskets and process fluid for contamination. Safety hazard - ventilate area.",
        "timeframe": {"Warning": "2 weeks", "Critical": "24-48 hrs"}
    },
    "NH3_ppm": {
        "category": "Gas & Emission", "unit": "ppm", "direction": "high_bad",
        "healthy_max": 6, "critical_max": 18,
        "issue": "High NH3 often comes from refrigerant/coolant leaks or chemical process upset.",
        "action": "Inspect refrigeration/coolant lines for leaks.",
        "timeframe": {"Warning": "2 weeks", "Critical": "2-3 days"}
    },
    "PM2_5_ugm3": {
        "category": "Gas & Emission", "unit": "ug/m3", "direction": "high_bad",
        "healthy_max": 35, "critical_max": 75,
        "issue": "Rising fine particulate matter suggests filter degradation or internal component wear/friction.",
        "action": "Replace/clean filters and inspect for abnormal component wear.",
        "timeframe": {"Warning": "2-3 weeks", "Critical": "3-5 days"}
    },
    "PM10_ugm3": {
        "category": "Gas & Emission", "unit": "ug/m3", "direction": "high_bad",
        "healthy_max": 50, "critical_max": 110,
        "issue": "High coarse particulates usually indicate dust ingress or seal/gasket wear.",
        "action": "Check enclosure seals and filtration system integrity.",
        "timeframe": {"Warning": "2-3 weeks", "Critical": "3-5 days"}
    },
    "Temperature_C": {
        "category": "Environmental", "unit": "C", "direction": "high_bad",
        "healthy_max": 35, "critical_max": 55,
        "issue": "Elevated equipment temperature points to cooling system inefficiency or overload.",
        "action": "Inspect cooling/ventilation system and check for overload conditions.",
        "timeframe": {"Warning": "1-2 weeks", "Critical": "24-48 hrs"}
    },
    "Humidity_pct": {
        "category": "Environmental", "unit": "%", "direction": "high_bad",
        "healthy_max": 55, "critical_max": 75,
        "issue": "High humidity increases corrosion risk and can affect electrical insulation.",
        "action": "Improve dehumidification/ventilation around the equipment.",
        "timeframe": {"Warning": "3-4 weeks", "Critical": "1 week"}
    },
    "AmbientTemperature_C": {
        "category": "Environmental", "unit": "C", "direction": "high_bad",
        "healthy_max": 33, "critical_max": 43,
        "issue": "High ambient temperature reduces cooling efficiency and accelerates component aging.",
        "action": "Improve site ventilation/cooling; consider load reduction during peak heat.",
        "timeframe": {"Warning": "2-3 weeks", "Critical": "3-5 days"}
    },
    "Pressure_bar": {
        "category": "Mechanical & Electrical", "unit": "bar", "direction": "high_bad",
        "healthy_max": 6.5, "critical_max": 9.0,
        "issue": "Elevated pressure suggests a blockage, valve malfunction, or pump/compressor over-output.",
        "action": "Inspect valves, lines for blockages and verify pump/compressor calibration.",
        "timeframe": {"Warning": "1-2 weeks", "Critical": "24-48 hrs"}
    },
    "Vibration_mms": {
        "category": "Mechanical & Electrical", "unit": "mm/s", "direction": "high_bad",
        "healthy_max": 2.8, "critical_max": 7.0,
        "issue": "Rising vibration is a strong indicator of bearing wear, shaft misalignment or imbalance.",
        "action": "Perform vibration analysis; inspect bearings, coupling and shaft alignment.",
        "timeframe": {"Warning": "1-2 weeks", "Critical": "12-48 hrs"}
    },
    "MotorCurrent_A": {
        "category": "Mechanical & Electrical", "unit": "A", "direction": "high_bad",
        "healthy_max": 12, "critical_max": 22,
        "issue": "High motor current indicates mechanical overload, winding issues or bearing friction.",
        "action": "Check for mechanical binding, inspect motor windings and load conditions.",
        "timeframe": {"Warning": "1-2 weeks", "Critical": "24-48 hrs"}
    },
    "Voltage_V": {
        "category": "Mechanical & Electrical", "unit": "V", "direction": "range",
        "healthy_min": 210, "healthy_max": 240,
        "critical_min": 195, "critical_max": 255,
        "issue": "Voltage outside the normal band stresses insulation and electronic components.",
        "action": "Check power supply stability, transformer tap settings and grounding.",
        "timeframe": {"Warning": "2 weeks", "Critical": "24-48 hrs"}
    },
    "RPM": {
        "category": "Mechanical & Electrical", "unit": "rpm", "direction": "high_bad",
        "healthy_max": 1550, "critical_max": 1800,
        "issue": "Overspeed condition suggests control system malfunction or load mismatch.",
        "action": "Verify speed controller/governor settings and load matching.",
        "timeframe": {"Warning": "1-2 weeks", "Critical": "24-48 hrs"}
    },
    "OilTemperature_C": {
        "category": "Mechanical & Electrical", "unit": "C", "direction": "high_bad",
        "healthy_max": 70, "critical_max": 95,
        "issue": "High oil temperature indicates lubrication breakdown, low oil level or excessive friction.",
        "action": "Check oil level/quality and inspect lubrication system and cooling.",
        "timeframe": {"Warning": "1 week", "Critical": "12-24 hrs"}
    },
    "FlowRate_Lmin": {
        "category": "Mechanical & Electrical", "unit": "L/min", "direction": "low_bad",
        "healthy_min": 85, "critical_min": 55,
        "issue": "Dropping flow rate points to blockage, pump wear, or leaks in the line.",
        "action": "Inspect pump condition, filters and piping for blockages/leaks.",
        "timeframe": {"Warning": "1-2 weeks", "Critical": "24-48 hrs"}
    },
    "EquipmentAge_days": {
        "category": "Maintenance History", "unit": "days", "direction": "high_bad",
        "healthy_max": 1000, "critical_max": 1800,
        "issue": "Older equipment has statistically higher failure probability due to cumulative wear.",
        "action": "Increase inspection frequency and plan for component replacement/overhaul.",
        "timeframe": {"Warning": "Ongoing - plan overhaul", "Critical": "Plan replacement soon"}
    },
    "DaysSinceMaintenance": {
        "category": "Maintenance History", "unit": "days", "direction": "high_bad",
        "healthy_max": 45, "critical_max": 120,
        "issue": "Extended time since last maintenance allows minor issues to compound into failures.",
        "action": "Schedule maintenance immediately; overdue servicing is a leading failure driver.",
        "timeframe": {"Warning": "1-2 weeks", "Critical": "Immediate"}
    },
    "PreviousFailures": {
        "category": "Maintenance History", "unit": "count", "direction": "high_bad",
        "healthy_max": 0, "critical_max": 3,
        "issue": "A history of repeated failures indicates a recurring root cause that hasn't been fully resolved.",
        "action": "Conduct a full failure history review to identify the recurring/unresolved root cause.",
        "timeframe": {"Warning": "2 weeks", "Critical": "Immediate"}
    },
}

# Higher weight = more influential in overall priority ranking
CATEGORY_WEIGHT = {
    "Maintenance History": 1.3,
    "Mechanical & Electrical": 1.2,
    "Environmental": 1.0,
    "Gas & Emission": 1.0,
}


def _severity_of(param, value, rule):
    """Return (severity, distance_score) for a single parameter."""
    direction = rule["direction"]

    if direction == "high_bad":
        if value <= rule["healthy_max"]:
            return "Healthy", 0.0
        elif value <= rule["critical_max"]:
            span = max(rule["critical_max"] - rule["healthy_max"], 1e-6)
            return "Warning", (value - rule["healthy_max"]) / span
        else:
            span = max(rule["critical_max"] - rule["healthy_max"], 1e-6)
            return "Critical", 1.0 + (value - rule["critical_max"]) / span

    if direction == "low_bad":
        if value >= rule["healthy_min"]:
            return "Healthy", 0.0
        elif value >= rule["critical_min"]:
            span = max(rule["healthy_min"] - rule["critical_min"], 1e-6)
            return "Warning", (rule["healthy_min"] - value) / span
        else:
            span = max(rule["healthy_min"] - rule["critical_min"], 1e-6)
            return "Critical", 1.0 + (rule["critical_min"] - value) / span

    if direction == "range":
        if rule["healthy_min"] <= value <= rule["healthy_max"]:
            return "Healthy", 0.0
        if rule["critical_min"] <= value <= rule["critical_max"]:
            dist = min(abs(value - rule["healthy_min"]), abs(value - rule["healthy_max"]))
            span = max(rule["healthy_min"] - rule["critical_min"], rule["critical_max"] - rule["healthy_max"], 1e-6)
            return "Warning", dist / span
        dist = min(abs(value - rule["critical_min"]), abs(value - rule["critical_max"]))
        span = max(rule["healthy_min"] - rule["critical_min"], rule["critical_max"] - rule["healthy_max"], 1e-6)
        return "Critical", 1.0 + dist / span

    return "Healthy", 0.0


def _normal_range_text(rule):
    d = rule["direction"]
    if d == "high_bad":
        return f"<= {rule['healthy_max']}"
    if d == "low_bad":
        return f">= {rule['healthy_min']}"
    if d == "range":
        return f"{rule['healthy_min']} - {rule['healthy_max']}"
    return "-"


def analyze_root_causes(data):
    """
    Runs every reading against its threshold rule and returns a prioritized
    list of root-cause factors (Warning/Critical only), sorted by priority.
    """
    findings = []

    for param, value in data.items():
        rule = THRESHOLDS.get(param)
        if not rule:
            continue

        severity, score = _severity_of(param, value, rule)
        if severity == "Healthy":
            continue

        weight = CATEGORY_WEIGHT.get(rule["category"], 1.0)
        weighted_score = score * weight
        priority = "High" if severity == "Critical" else "Medium"

        findings.append({
            "parameter": param.replace("_", " "),
            "category": rule["category"],
            "value": value,
            "unit": rule["unit"],
            "normal_range": _normal_range_text(rule),
            "severity": severity,
            "priority": priority,
            "issue": rule["issue"],
            "action": rule["action"],
            "timeframe": rule["timeframe"][severity],
            "_score": weighted_score
        })

    # Highest weighted deviation first = highest priority
    findings.sort(key=lambda f: f["_score"], reverse=True)
    for f in findings:
        del f["_score"]

    return findings


def analyze_maintenance_log_risk(data):
    """
    Focused risk read-out purely from the maintenance-history fields,
    since these are the strongest leading indicators of upcoming failure.
    """
    age = data.get("EquipmentAge_days", 0)
    days_since = data.get("DaysSinceMaintenance", 0)
    prev_failures = data.get("PreviousFailures", 0)

    score = 0
    notes = []

    if days_since > 120:
        score += 3
        notes.append("Maintenance is critically overdue (>120 days).")
    elif days_since > 45:
        score += 2
        notes.append("Maintenance is overdue (>45 days since last service).")
    else:
        notes.append("Maintenance schedule is up to date.")

    if prev_failures > 3:
        score += 3
        notes.append("Recurring failure pattern detected (>3 previous failures) - likely unresolved root cause.")
    elif prev_failures > 0:
        score += 1
        notes.append(f"{int(prev_failures)} previous failure(s) on record - monitor for recurrence.")
    else:
        notes.append("No previous failures on record.")

    if age > 1800:
        score += 2
        notes.append("Equipment is aging (>1800 days) - wear-related failure risk increases.")
    elif age > 1000:
        score += 1
        notes.append("Equipment is moderately aged - schedule proactive checks.")

    if score >= 6:
        level, color = "High", "#dc2626"
    elif score >= 3:
        level, color = "Medium", "#ea580c"
    else:
        level, color = "Low", "#16a34a"

    return {
        "level": level,
        "color": color,
        "notes": notes,
        "days_since_maintenance": days_since,
        "previous_failures": prev_failures,
        "equipment_age": age
    }


# ===============================
# Home Page
# ===============================

@app.route("/")
def home():
    return render_template("index.html")

# ===============================
# Prediction
# ===============================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        data = {
            "NOx_ppm": float(request.form["NOx_ppm"]),
            "SOx_ppm": float(request.form["SOx_ppm"]),
            "CO_ppm": float(request.form["CO_ppm"]),
            "CO2_ppm": float(request.form["CO2_ppm"]),
            "H2S_ppm": float(request.form["H2S_ppm"]),
            "NH3_ppm": float(request.form["NH3_ppm"]),
            "PM2_5_ugm3": float(request.form["PM2_5_ugm3"]),
            "PM10_ugm3": float(request.form["PM10_ugm3"]),
            "Temperature_C": float(request.form["Temperature_C"]),
            "Humidity_pct": float(request.form["Humidity_pct"]),
            "Pressure_bar": float(request.form["Pressure_bar"]),
            "Vibration_mms": float(request.form["Vibration_mms"]),
            "MotorCurrent_A": float(request.form["MotorCurrent_A"]),
            "Voltage_V": float(request.form["Voltage_V"]),
            "RPM": float(request.form["RPM"]),
            "OilTemperature_C": float(request.form["OilTemperature_C"]),
            "FlowRate_Lmin": float(request.form["FlowRate_Lmin"]),
            "EquipmentAge_days": float(request.form["EquipmentAge_days"]),
            "DaysSinceMaintenance": float(request.form["DaysSinceMaintenance"]),
            "PreviousFailures": float(request.form["PreviousFailures"]),
            "AmbientTemperature_C": float(request.form["AmbientTemperature_C"])
        }

        df = pd.DataFrame([data])

        prediction = int(model.predict(df)[0])

        confidence = round(
            max(model.predict_proba(df)[0]) * 100,
            2
        )

        root_causes = analyze_root_causes(data)
        maintenance_risk = analyze_maintenance_log_risk(data)

        return render_template(
            "index.html",
            result=True,
            status=labels[prediction],
            recommendation=recommendations[prediction],
            confidence=confidence,
            color=colors[prediction],
            risk_timeframe=overall_risk_timeframe[prediction],
            root_causes=root_causes,
            maintenance_risk=maintenance_risk
        )

    except Exception as e:

        return render_template(
            "index.html",
            error=str(e)
        )

# ===============================
# Run
# ===============================

if __name__ == "__main__":
    app.run(debug=True)